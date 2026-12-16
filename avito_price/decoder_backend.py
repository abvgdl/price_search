import json
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter


def missing_snapshot_files(snapshot):
    required = {"config.json", "tokenizer_config.json", "tokenizer.json"}
    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        required.update(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    else:
        required.add("model.safetensors")
    return sorted(
        name
        for name in required
        if not (snapshot / name).is_file() or not (snapshot / name).stat().st_size
    )


def decoder_source(model_id, revision):
    cache_dir = os.environ.get("AVITO_DECODER_HUB_CACHE")
    if not cache_dir:
        return model_id, {"revision": revision}

    from huggingface_hub import snapshot_download

    cache = Path(cache_dir).expanduser().resolve()
    snapshot = cache / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision
    if missing_snapshot_files(snapshot):
        print(f"Downloading {model_id}@{revision} to {cache}", flush=True)
        snapshot = Path(
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                cache_dir=cache,
                max_workers=2,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
            )
        )
    missing = missing_snapshot_files(snapshot)
    if missing:
        raise FileNotFoundError(f"Incomplete checkpoint in {snapshot}: {', '.join(missing)}")
    print(f"Loading complete {model_id}@{revision} from {snapshot}", flush=True)
    return str(snapshot), {"local_files_only": True}


class CudaDecoder:
    def __init__(self, settings):
        os.environ["USE_TF"] = "0"
        os.environ["USE_TORCH"] = "1"
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The 4-bit smoke test and LLM decoding require CUDA")
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        self.torch = torch
        self.device = torch.device("cuda:0")
        self.settings = settings
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        total_bytes = torch.cuda.get_device_properties(self.device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, settings["max_vram_gib"] * 1024**3 / total_bytes), self.device
        )
        torch.cuda.reset_peak_memory_stats(self.device)
        source, load_options = decoder_source(settings["model"], settings["revision"])
        started = perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            source, trust_remote_code=False, **load_options
        )
        factory = AutoModelForImageTextToText if settings["multimodal"] else AutoModelForCausalLM
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=self.dtype,
        )
        self.model = factory.from_pretrained(
            source,
            trust_remote_code=False,
            **load_options,
            device_map={"": 0},
            dtype=self.dtype,
            quantization_config=quant,
            use_safetensors=True,
        ).eval()
        if not self.model.is_loaded_in_4bit:
            raise RuntimeError("The model was not loaded in 4-bit mode")
        torch.cuda.synchronize(self.device)
        self.loading_seconds = perf_counter() - started
        self.check_budget()
        self.load_memory = self.memory()

    def begin_mode(self):
        self.torch.cuda.reset_peak_memory_stats(self.device)

    def memory(self):
        return {
            "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(self.device),
        }

    def check_budget(self):
        if self.memory()["peak_reserved_bytes"] > self.settings["max_vram_gib"] * 1024**3:
            raise RuntimeError(
                "Peak CUDA memory reserved by PyTorch exceeded the configured budget"
            )

    def metadata(self):
        return {
            **self.memory(),
            "load_seconds": self.loading_seconds,
            "compute_dtype": str(self.dtype),
            "loading_memory": self.load_memory,
            "device": self.torch.cuda.get_device_name(self.device),
            "quantization": "bitsandbytes NF4 double quant",
            "versions": {
                name: version(name)
                for name in ("torch", "transformers", "accelerate", "bitsandbytes")
            },
        }

    def generate(self, messages):
        from transformers import GenerationConfig

        started = perf_counter()
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        input_tokens = inputs["input_ids"].shape[1]
        if input_tokens > self.settings["max_input_tokens"]:
            return {
                "response": "",
                "input_tokens": input_tokens,
                "output_tokens": 0,
                "seconds": perf_counter() - started,
                "status": "context_limit",
            }
        inputs = {
            key: inputs[key].to(self.device)
            for key in ("input_ids", "attention_mask")
            if key in inputs
        }
        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        config = GenerationConfig(
            do_sample=False,
            max_new_tokens=self.settings["max_new_tokens"],
            eos_token_id=eos,
            pad_token_id=self.tokenizer.eos_token_id if pad is None else pad,
        )
        with self.torch.inference_mode():
            continuation = self.model.generate(**inputs, generation_config=config)[0, input_tokens:]
        self.torch.cuda.synchronize(self.device)
        self.check_budget()
        return {
            "response": self.tokenizer.decode(continuation, skip_special_tokens=True),
            "input_tokens": input_tokens,
            "output_tokens": continuation.numel(),
            "seconds": perf_counter() - started,
            "status": "generated",
        }

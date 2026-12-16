"""Compare optional Qwen3.5 CUDA kernels in the working decoder environment."""

import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import copy2
from tempfile import mkdtemp

CAUSAL_WHEEL = (
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
    "causal_conv1d-1.7.0%2Bcu11torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl"
    "#sha256=e492f1188528b20fa7b1808123be2cb402c87a7e6d2ecd7081a486488e52aa8c"
)
KERNEL_PACKAGES = (
    "fla-core==0.5.0",
    "flash-linear-attention==0.5.0",
    "einops==0.8.1",
    CAUSAL_WHEEL,
)
REQUIRED_RUNTIME = ["Linux", "x86_64", "cpython-310", "2.7.1+cu118", "11.8", True]
RUNTIME_PROBE = """
import json, platform, sys
import torch, triton
assert torch.cuda.is_available(), 'CUDA недоступна'
print(json.dumps([platform.system(), platform.machine(), sys.implementation.cache_tag,
                  torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi()]))
"""


def benchmark(python, env, code_dir, output_dir, train_csv):
    """Use the working Python without installing anything into it."""
    root = Path(output_dir).resolve()
    code = Path(code_dir).resolve()
    reports = root / "kernel_benchmarks"
    reports.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="qwen_", dir=reports))
    wheels = Path(mkdtemp(prefix="qwen_kernels_", dir=code))
    isolated = {**env, "PYTHONUNBUFFERED": "1"}
    search_path = [str(code)]
    if isolated.get("PYTHONPATH"):
        search_path.append(isolated["PYTHONPATH"])
    isolated["PYTHONPATH"] = os.pathsep.join(search_path)
    print("Отчёт и журналы", run, flush=True)
    runtime = json.loads(
        subprocess.check_output([python, "-c", RUNTIME_PROBE], env=isolated, text=True)
    )
    if runtime != REQUIRED_RUNTIME:
        raise RuntimeError(f"Готовое колесо рассчитано на {REQUIRED_RUNTIME}, найдено {runtime}")
    run_logged(
        [
            python,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--only-binary=:all:",
            "--target",
            str(wheels),
            *KERNEL_PACKAGES,
        ],
        run / "install.log",
        code,
        isolated,
    )
    accelerated = {**isolated, "PYTHONPATH": os.pathsep.join((str(wheels), isolated["PYTHONPATH"]))}
    for label, worker_env in (("reference", isolated), ("accelerated", accelerated)):
        command = [
            python,
            str(Path(__file__).resolve()),
            label,
            str(root),
            str(run),
            str(train_csv),
        ]
        run_logged(command, run / f"{label}.log", code, worker_env)
    fast_log = (run / "accelerated.log").read_text(encoding="utf-8").lower()
    if any(
        ("falling back" in line and ("causal_conv1d" in line or "delta_rule" in line))
        or "the fast path is not available" in line
        for line in fast_log.splitlines()
    ):
        raise RuntimeError(
            f"Qwen всё ещё использует резервные операции. Журнал {run / 'accelerated.log'}"
        )
    baselines = json.loads((run / "reference.json").read_text())
    optimized = json.loads((run / "accelerated.json").read_text())
    report = summarize(baselines, optimized)
    report_path = run / "comparison.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report_path, accelerated


def run_logged(command, log_path, code, env):
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command,
            cwd=code,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as child:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            status = child.wait()
    if status:
        raise RuntimeError(f"Код выхода {status}. Журнал {log_path}")


def measure(label, root, run, train_csv):
    from importlib.metadata import PackageNotFoundError, version

    import yaml

    from avito_price.decoder_backend import CudaDecoder
    from avito_price.decoder_data import write_json
    from avito_price.decoder_prompt import MODES, build_prompt
    from avito_price.llm_decoder import decode_mode, locked_inputs

    versions = {}
    for name in ("triton", "causal-conv1d", "fla-core", "flash-linear-attention"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    if label == "reference" and (
        versions["causal-conv1d"] or versions["fla-core"] or versions["flash-linear-attention"]
    ):
        raise RuntimeError("В контрольном окружении уже установлены ускоренные ядра Qwen")
    if label == "accelerated":
        from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )

        if not all(
            map(
                callable,
                (
                    causal_conv1d_fn,
                    causal_conv1d_update,
                    chunk_gated_delta_rule,
                    fused_recurrent_gated_delta_rule,
                ),
            )
        ):
            raise RuntimeError("Не удалось импортировать функции ускоренных ядер")

    config = yaml.safe_load(Path("avito_price/conf/llm_decoder.yaml").read_text(encoding="utf-8"))
    config["data"]["train"] = str(train_csv)
    dialogues, rows, demos, lock = locked_inputs(config, root, "smoke")
    decoder = CudaDecoder(config["decoder"])
    answers = {}
    warmup_seconds = {}
    memory = {}
    for mode in MODES:
        prompt = build_prompt(dialogues[0], rows[0]["candidates"][: lock["k"]], demos, mode)
        warmup = decoder.generate(prompt)
        warmup_seconds[mode] = warmup["seconds"]
        decoder.begin_mode()
        answers[mode] = decode_mode(decoder, dialogues, rows, demos, lock, mode, run / label / mode)
        memory[mode] = decoder.memory()
    write_json(
        run / f"{label}.json",
        {
            "model": config["decoder"],
            "inference": decoder.metadata(),
            "packages": versions,
            "lock": lock,
            "answers": answers,
            "memory": memory,
            "warmup_seconds": warmup_seconds,
        },
    )


def summarize(reference, accelerated):
    if reference["lock"] != accelerated["lock"] or reference["model"] != accelerated["model"]:
        raise ValueError("Изменились входы или конфигурация модели")
    modes = {}
    for mode, before in reference["answers"].items():
        after = accelerated["answers"][mode]
        if [(r["row_id"], r["input_tokens"]) for r in before] != [
            (r["row_id"], r["input_tokens"]) for r in after
        ]:
            raise ValueError(f"Разный набор входов в режиме {mode}")
        if any(
            (a["status"] == "context_limit") != (b["status"] == "context_limit")
            for a, b in zip(before, after)
        ):
            raise ValueError(f"Разный результат проверки контекста в режиме {mode}")
        compared = [(a, b) for a, b in zip(before, after) if a["status"] != "context_limit"]
        before_seconds = sum(a["seconds"] for a, _ in compared)
        after_seconds = sum(b["seconds"] for _, b in compared)
        modes[mode] = {
            "compared": len(compared),
            "reference_seconds": before_seconds,
            "accelerated_seconds": after_seconds,
            "speedup": before_seconds / after_seconds if after_seconds else None,
            "changed_decisions": sum(
                (a["status"], a.get("id"), a["prediction"])
                != (b["status"], b.get("id"), b["prediction"])
                for a, b in compared
            ),
            "reference_output_tokens": sum(a["output_tokens"] for a, _ in compared),
            "accelerated_output_tokens": sum(b["output_tokens"] for _, b in compared),
            "reference_peak_reserved_gib": reference["memory"][mode]["peak_reserved_bytes"]
            / 1024**3,
            "accelerated_peak_reserved_gib": accelerated["memory"][mode]["peak_reserved_bytes"]
            / 1024**3,
        }
    return {
        "modes": modes,
        "reference_packages": reference["packages"],
        "accelerated_packages": accelerated["packages"],
    }


def run_accelerated_pilot(python, env, code_dir, output_dir, train_csv, report_path):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    modes = report["modes"].values()
    if not all(
        row["speedup"] and row["speedup"] > 1 and not row["changed_decisions"] for row in modes
    ):
        raise RuntimeError(
            "Короткий прогон не подтвердил ускорение с теми же решениями в обоих режимах"
        )
    source = Path(output_dir).resolve()
    root = Path(report_path).resolve().parent / "experiment"
    for relative in (
        "control/val_rankings.jsonl",
        "fold/metrics.json",
        "fold/demos.json",
        "fold/pilot_rankings.jsonl",
    ):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(source / relative, target)
    metrics = root / "pilot" / "qwen" / "metrics.json"
    if not metrics.is_file():
        run_logged(
            [
                python,
                "-u",
                "-m",
                "avito_price.llm_decoder",
                "phase=pilot",
                "hydra.run.dir=.",
                f"output_dir={json.dumps(str(root))}",
                f"data.train={json.dumps(str(train_csv))}",
            ],
            root / "pilot.log",
            code_dir,
            env,
        )
    print("Итоги ускоренного пилота", metrics, flush=True)
    return metrics


if __name__ == "__main__":
    mode, original, report_directory, data = sys.argv[1:]
    measure(mode, Path(original), Path(report_directory), Path(data))

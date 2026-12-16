import numpy as np

from .candidates import extract_candidates
from .data import NONE
from .pair_io import batches, group, key, save

LETTERS = "ABCDEFGHI"


def question(d, options):
    lines = [d.vertical] + [("SELLER: " if m.side else "BUYER: ") + m.text for m in d.messages]
    return "\n".join(
        lines
        + ["Варианты"]
        + [f"{letter} — {t}" for letter, t in zip(LETTERS, options)]
        + ["Ответ:"]
    )


def demos(config, train, ds):
    forbidden = {group(d) for d in ds}
    messages = []
    for i, index in config["examples"]:
        d = train[i]
        if group(d) in forbidden:
            raise ValueError(f"Overlapping demonstration {i}")
        opts = [NONE] + list(dict.fromkeys(x.text for x in extract_candidates(d, "extended")))
        opts.insert(index, opts.pop(opts.index(d.target)))
        assert opts[index] == d.target
        messages.extend(
            [
                dict(role="user", content=question(d, opts)),
                dict(role="assistant", content=LETTERS[index]),
            ]
        )
    return messages


def tokenize(tok, msgs, n):
    prompt = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )

    def encode(x):
        return tok.encode(x, add_special_tokens=False)

    ids = encode(prompt)
    for prefix in ("", " "):
        full = [encode(prompt + prefix + letter) for letter in LETTERS[:n]]
        if all(x[:-1] == ids for x in full) and len({x[-1] for x in full}) == n:
            return ids, [x[-1] for x in full]
    raise ValueError("Answer letters are not distinct single tokens in the chat template")


def score(root, folder, name, cfg, train, ds, pool):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    from .decoder_backend import decoder_source

    spec = cfg[name]
    source, opts = decoder_source(spec["model"], spec["revision"])
    tok = AutoTokenizer.from_pretrained(source, **opts)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = None
    checked = False

    @torch.inference_mode()
    def forward(items):
        nonlocal model, checked
        if model is None:
            factory = AutoModelForImageTextToText if name == "qwen" else AutoModelForCausalLM
            model = factory.from_pretrained(
                source,
                **opts,
                device_map={"": 0},
                dtype=torch.bfloat16,
                use_safetensors=True,
                attn_implementation="sdpa",
            ).eval()

        def infer(rows):
            batch = tok.pad({"input_ids": [x[0] for x in rows]}, return_tensors="pt").to("cuda")
            logits = (
                model(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    use_cache=False,
                    logits_to_keep=1,
                )
                .logits[:, -1]
                .float()
            )
            return [z[ids].tolist() for z, (_, ids) in zip(logits, rows)]

        if checked == "single":
            return [infer([x])[0] for x in items]
        z = infer(items)
        if not checked and len(items) > 1:
            j = len(items) - 1
            single = infer([items[j]])[0]
            delta = float(np.max(np.abs(softmax(single) - softmax(z[j]))))
            save(
                folder / (name + "_batch.json"),
                dict(max_abs_delta=delta, single=single, batched=z[j]),
            )
            if delta > cfg["tolerance"] or np.argmax(single) != np.argmax(z[j]):
                print("Batch mismatch, falling back to single rows")
                checked = "single"
            else:
                checked = True
        if checked == "single" and len(items) > 1:
            return [infer([x])[0] for x in items]
        return z

    assert 1 <= cfg["k"] <= 8
    examples = demos(cfg, train, ds)
    save(folder / "examples.json", examples)
    for shot in cfg["shots"]:
        messages = [dict(role="system", content=cfg["prompt"])] + (
            examples if shot == "few" else []
        )
        tasks, plan = [], []
        for d, r in zip(ds, pool, strict=True):
            candidates = r["opts"][1:]
            rotations = []
            for shift in range(min(cfg["tta"], len(candidates))):
                order = [NONE] + candidates[shift:] + candidates[:shift]
                text = question(d, order)
                encoded = tokenize(tok, messages + [dict(role="user", content=text)], len(order))
                if len(encoded[0]) > cfg["max_length"]:
                    raise ValueError("Increase max_length for row " + d.chat_id)
                tasks.append((encoded, len(encoded[0]), encoded))
                rotations.append(([order.index(t) for t in r["opts"]], key(encoded)))
            plan.append(rotations)
        logits = iter(batches(root / (name + ".db"), spec, tasks, cfg["batch"], forward))
        data = []
        for r, rotations in zip(pool, plan):
            raw = [[z[i] for i in perm] for perm, _ in rotations for z in [next(logits)]] or [[0.0]]
            probs = np.mean([softmax(z) for z in raw], axis=0)
            data.append(
                dict(
                    id=r["id"],
                    options=r["opts"],
                    logits=raw,
                    order=rotations,
                    p=probs.tolist(),
                    prediction=r["opts"][int(probs.argmax())],
                )
            )
        save(folder / f"{name}_{shot}.json", data)


def softmax(z):
    p = np.exp(np.asarray(z, dtype=float) - np.max(z))
    return p / p.sum()

"""Model adapters for stage 5. Jobs share tokenization and training semantics, never weights."""

import math
import random
import time
from dataclasses import replace

import torch
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    RobertaForQuestionAnswering,
    RobertaTokenizerFast,
)

from .data import NONE
from .encoder_ranker import load_tokenizer
from .pair_io import batches, read
from .pair_qa import decode, marginal, windows
from .stage4_store import Store, digest
from .stage5_model import MODELS, create, examples, forward
from .stage5_train import predict, release


def specification(name):
    kind = {"P": "presence", "L": "list", "Q": "qa", "O": "qa"}.get(name[0], "binary")
    size = (
        "ru"
        if kind == "qa" or name in ("R3", "L2", "P3")
        else "base"
        if name in ("R2", "V2")
        else "small"
    )
    return dict(
        name=name,
        kind=kind,
        size=size,
        k=8,
        length=512 if kind in ("list", "presence", "qa") else 256,
        epochs=6 if kind == "qa" else 4 if size == "ru" else 5,
        lr=1e-5 if name == "Q1" or (size != "small" and kind != "qa") else 2e-5,
        model=MODELS[size][0],
        revision=MODELS[size][1],
        stride=128,
        tokens=18,
        top=5,
        question="Какая максимальная цена приемлема для покупателя?",
    )


def make(folder, spec, local):
    directory = folder / "models" / spec["name"] / "architecture"
    if spec["name"] in ("R0", "V0"):
        from safetensors.torch import load_file

        inp = folder / "inputs"
        tok = load_tokenizer(inp / "tokenizer", None)
        net = AutoModelForSequenceClassification.from_config(
            AutoConfig.from_pretrained(inp / "architecture")
        )
        weights = (
            load_file(str(inp / "checkpoint/model.safetensors"))
            if spec["name"] == "R0"
            else torch.load(inp / "B_validator.pt", map_location="cpu", weights_only=True)
        )
        net.load_state_dict(weights)
        return tok, net
    if spec["kind"] != "qa":
        return create(spec, directory, not local)
    if local:
        tok = RobertaTokenizerFast.from_pretrained(directory)
        net = RobertaForQuestionAnswering(AutoConfig.from_pretrained(directory))
    else:
        tok = RobertaTokenizerFast.from_pretrained(spec["model"], revision=spec["revision"])
        net = RobertaForQuestionAnswering.from_pretrained(
            spec["model"], revision=spec["revision"], use_safetensors=False
        )
        tok.save_pretrained(directory)
        net.config.save_pretrained(directory)
    return tok, net


def rows_for(ds, rows, groups, ids, tok, spec, training):
    if spec["kind"] == "qa":
        data = []
        for i in ids:
            windows_i, status = windows(ds[i], tok, spec)
            if status in ("aligned", "none"):
                data.extend(windows_i)
        return data
    if spec["kind"] == "presence":
        from .dialogue_presence import dialogue_document

        result = []
        for i in ids:
            ids_i = tok.encode(dialogue_document(ds[i]), truncation=True, max_length=spec["length"])
            result.append(
                dict(i=i, ids=ids_i, blocks=None, n=len(ids_i), y=int(ds[i].target != NONE))
            )
        return result
    if training and spec["name"].startswith("R"):
        ids = [
            i
            for i in ids
            if len(groups[i]) > 1
            and ds[i].target != NONE
            and any(c.text == ds[i].target for c in groups[i])
        ]
    if training and spec["name"] == "V1":
        spec = dict(spec, k=1)
    return examples(ds, rows, groups, ids, tok, spec)


def batch_loss(net, tok, rows, spec, device, seed=None):
    if spec["kind"] == "qa":
        batch = tok.pad({"input_ids": [x[0] for x in rows]}, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            return marginal(net(**batch), rows)
    logits = forward(net, tok, rows, device, seed)
    return torch.nn.functional.cross_entropy(
        logits, torch.tensor([x["y"] for x in rows], device=device)
    )


def fit(folder, spec, ds, rows, groups, fit_ids, dev_ids, deadline, device="cuda", batch=32):
    store = Store(folder / "models", spec["name"])
    torch.manual_seed(42)
    done = store.read("trained.json")
    resume = store.restore("resume") if not done else None
    tok, net = make(folder, spec, bool(done or resume))
    net.to(device)
    if not done:
        isqa = spec["kind"] == "qa"
        train, dev = [
            rows_for(ds, rows, groups, ids, tok, spec, True) for ids in (fit_ids, dev_ids)
        ]
        if not train or not dev:
            raise ValueError("Empty training or dev set")
        length = (lambda r: len(r[0])) if isqa else (lambda r: r["n"])
        train.sort(key=length)
        dev.sort(key=length)
        opt = torch.optim.AdamW(net.parameters(), lr=spec["lr"], weight_decay=0.01)
        history, first, micro = [], 0, batch
        if resume:
            state = torch.load(resume, map_location="cpu", weights_only=True)
            net.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            history, first, micro = state["history"], state["step"], state["micro"]
            torch.set_rng_state(state["rng"])
            if device == "cuda":
                torch.cuda.set_rng_state(state["gpu"])
            del state
        n = math.ceil(len(train) / batch)
        total = n * spec["epochs"]
        last = time.monotonic()

        def checkpoint(step):
            serial = (store.read("resume.json") or {"epoch": 0})["epoch"] + 1
            state = dict(
                model=net.state_dict(),
                opt=opt.state_dict(),
                history=history,
                step=step,
                micro=micro,
                rng=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state() if device == "cuda" else None,
            )
            store.checkpoint("resume", serial, lambda p: torch.save(state, p))

        for epoch in range(first // n, spec["epochs"]):
            if history:
                if (
                    len(history) - 1 - min(range(len(history)), key=lambda i: history[i]["loss"])
                    >= 2
                ):
                    break
                estimate = max(h["seconds"] for h in history)
                # Leave room to reload the best checkpoint and score the held-out rows.
                if first <= epoch * n and time.time() + 1.20 * estimate + 100 > deadline:
                    print("Недостаточно времени на следующую эпоху", flush=True)
                    break
            started = time.monotonic()
            order = list(range(n))
            random.Random(42 + epoch).shuffle(order)
            net.train()
            for step, j in enumerate(
                tqdm(order, desc=f"{spec['name']} {epoch + 1}/{spec['epochs']}"), epoch * n
            ):
                if step < first:
                    continue
                chunk = train[j * batch : (j + 1) * batch]
                warm = max(1, int(0.1 * total))
                opt.param_groups[0]["lr"] = spec["lr"] * min(
                    (step + 1) / warm, (total - step) / max(1, total - warm)
                )
                while True:
                    opt.zero_grad(set_to_none=True)
                    try:
                        for k in range(0, len(chunk), micro):
                            sub = chunk[k : k + micro]
                            loss = batch_loss(net, tok, sub, spec, device, 42 + epoch * 100000)
                            (loss * (len(sub) / len(chunk))).backward()
                        break
                    except torch.cuda.OutOfMemoryError:
                        if micro == 1:
                            raise
                        micro //= 2
                        release()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                if time.monotonic() - last > 300 and step + 1 < (epoch + 1) * n:
                    checkpoint(step + 1)
                    last = time.monotonic()
            net.eval()
            value = 0.0
            with torch.inference_mode():
                for j in range(0, len(dev), micro):
                    sub = dev[j : j + micro]
                    value += batch_loss(net, tok, sub, spec, device).item() * len(sub) / len(dev)
            if not math.isfinite(value):
                raise ValueError("Invalid dev loss")
            if not history or value < min(h["loss"] for h in history):
                store.put("best.pt", lambda p: torch.save(net.state_dict(), p))
            seconds = (time.monotonic() - started) * n / max(1, min(n, (epoch + 1) * n - first))
            history.append(dict(epoch=epoch + 1, loss=value, seconds=seconds, micro=micro))
            print(
                spec["name"],
                history[-1],
                "осталось секунд",
                int(deadline - time.time()),
                flush=True,
            )
            store.save_json("history.json", history)
            checkpoint((epoch + 1) * n)
            last = time.monotonic()
        done = dict(
            spec=spec,
            loss=min(h["loss"] for h in history),
            epochs=len(history),
            fit=len(train),
            dev=len(dev),
            sha=digest(store.root / "best.pt"),
        )
        store.save_json("trained.json", done)
        del opt, train, dev
        for p in store.root.glob("resume*"):
            p.unlink()
        release()
    if done["spec"] != spec or digest(store.root / "best.pt") != done["sha"]:
        raise ValueError("Mismatched model")
    net.load_state_dict(torch.load(store.root / "best.pt", map_location="cpu", weights_only=True))
    return tok, net.eval()


def restore(folder, name, device="cuda"):
    root = folder / "models" / name
    if name in ("R0", "V0"):
        spec = specification(name)
        tok, net = make(folder, spec, False)
    else:
        info = read(root / "trained.json")
        spec = info["spec"]
        tok, net = make(folder, spec, True)
        if digest(root / "best.pt") != info["sha"]:
            raise ValueError("Invalid best.pt")
        net.load_state_dict(torch.load(root / "best.pt", map_location="cpu", weights_only=True))
    return spec, tok, net.to(device).eval()


@torch.inference_mode()
def extract(folder, ds, spec, tok, net, device="cuda", *, batch_size=16):
    records = [windows(replace(d, target=None), tok, spec)[0] for d in ds]
    tasks = [(r[0], len(r[0]), r) for group in records for r in group]

    def infer(rows):
        batch = tok.pad({"input_ids": [r[0] for r in rows]}, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            out = net(**batch)
        return [
            [a[: len(r[0])].float().tolist(), b[: len(r[0])].float().tolist()]
            for r, a, b in zip(rows, out.start_logits, out.end_logits)
        ]

    info = read(folder / "models" / spec["name"] / "trained.json")
    values = iter(batches(folder / (spec["name"] + ".db"), info["sha"], tasks, batch_size, infer))
    return [decode(d, g, [next(values) for _ in g], spec) for d, g in zip(ds, records)]


def score(ds, rows, groups, spec, tok, net, device="cuda", *, batch_size=32):
    items = rows_for(ds, rows, groups, range(len(ds)), tok, spec, False)
    probs = predict(net, tok, items, device, batch_size)
    result = [[] for _ in ds]
    for item, p in zip(items, probs, strict=True):
        i = item["i"]
        if spec["kind"] == "list":
            result[i] = p[: 1 + len(groups[i])]
        else:
            result[i].append(p[1])
    return result

"""Resumable training on a single BF16 GPU. One writer, grouped batches and adaptive microbatches."""

import gc
import math
import random
import time

import torch
from torch.nn.functional import cross_entropy
from tqdm import tqdm

from .pair_io import read, save
from .stage4_store import Store
from .stage5_eval import compare_k, evaluate
from .stage5_model import create, examples, forward


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def predict(net, tok, items, device, size):
    net.eval()
    order = sorted(range(len(items)), key=lambda i: -items[i]["n"])
    values = [None] * len(items)
    pos = 0
    with tqdm(total=len(order), desc="predict") as bar:
        while pos < len(order):
            ids = order[pos : pos + size]
            try:
                p = forward(net, tok, [items[i] for i in ids], device).softmax(-1).cpu().tolist()
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                size //= 2
                release()
                continue
            for i, v in zip(ids, p):
                values[i] = v
            pos += len(ids)
            bar.update(len(ids))
    return values


def train(folder, spec, ds, rows, groups, fit, dev, infer, config, device, weights=None):
    store = Store(folder / "models", spec["name"])
    done = store.read("done.json")
    if done:
        print("Завершено ранее", spec["name"])
        return done
    seed = config["seed"]
    torch.manual_seed(seed)
    checkpoint = store.restore("resume")
    tok, net = create(spec, store.root / "architecture", not checkpoint)
    net.to(device)
    trainrows = examples(ds, rows, groups, fit, tok, spec)
    held = examples(ds, rows, groups, dev, tok, spec)
    trainrows.sort(key=lambda x: x["n"])
    bs = config["batch"]
    opt = torch.optim.AdamW(net.parameters(), lr=spec["lr"])
    history = []
    best_loss = float("inf")
    first = 0
    micro = bs
    before = 0.0
    started = time.monotonic()
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, best_loss, first, micro, before = [
            state[k] for k in ("history", "best", "epoch", "micro", "seconds")
        ]
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["gpu"])
        del state
        print("Продолжаю после эпохи", first)
    for epoch in range(first, spec["epochs"]):
        if (
            history
            and len(history) - min(range(len(history)), key=lambda j: history[j]["dev_loss"]) - 1
            >= config["patience"]
        ):
            break
        net.train()
        order = list(range(0, len(trainrows), bs))
        random.Random(seed + epoch).shuffle(order)
        total = 0.0
        for start in tqdm(order, desc=f"{spec['name']} {epoch + 1}/{spec['epochs']}"):
            batch = trainrows[start : start + bs]
            while True:
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                try:
                    for j in range(0, len(batch), micro):
                        chunk = batch[j : j + micro]
                        logits = forward(net, tok, chunk, device, seed + epoch * 100000)
                        y = torch.tensor([r["y"] for r in chunk], device=device)
                        losses = cross_entropy(logits, y, reduction="none")
                        if weights:
                            losses = losses * torch.tensor(
                                [weights.get(r["i"], 1.0) for r in chunk], device=device
                            )
                        loss = losses.sum() / len(batch)
                        loss.backward()
                        loss_sum += loss.item() * len(batch)
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                    micro //= 2
                    release()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss_sum
        probs = predict(net, tok, held, device, micro)
        dev_loss = -sum(math.log(max(p[r["y"]], 1e-14)) for p, r in zip(probs, held)) / len(held)
        history.append(
            dict(
                epoch=epoch + 1,
                loss=total / len(trainrows),
                dev_loss=dev_loss,
                seconds=before + time.monotonic() - started,
                micro=micro,
            )
        )
        print(history[-1], flush=True)
        if dev_loss < best_loss:
            store.put("best.pt", lambda p: torch.save(net.state_dict(), p))
            best_loss = dev_loss
        state = dict(
            history=history,
            best=best_loss,
            epoch=epoch + 1,
            micro=micro,
            model=net.state_dict(),
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
            seconds=before + time.monotonic() - started,
            gpu=torch.cuda.get_rng_state() if device == "cuda" else None,
        )
        store.checkpoint("resume", epoch + 1, lambda p, payload=state: torch.save(payload, p))
        del state
        store.save_json("history.json", history)
    del opt
    release()
    net.load_state_dict(torch.load(store.root / "best.pt", map_location="cpu", weights_only=True))
    scoring = examples(ds, rows, groups, infer, tok, spec)
    probs = predict(net, tok, scoring, device, micro)
    result = {str(i): [] for i in infer}
    for r, p in zip(scoring, probs):
        if spec["kind"] == "list":
            result[str(r["i"])] = p[: 1 + len(r["blocks"])]
        else:
            result[str(r["i"])].append(p[1])
    summary = dict(
        spec=spec,
        history=history,
        best_loss=best_loss,
        probabilities=result,
        training_examples=len(trainrows),
        seconds=before + time.monotonic() - started,
        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
    )
    store.save_json("done.json", summary)
    for path in store.root.glob("resume*"):
        path.unlink()
    return summary


def as_rank(row, p, kind):
    if not p:
        return "NONE", -1.0
    if kind == "list":
        j = max(range(1, len(p)), key=p.__getitem__)
        return row["options"][j - 1]["text"], p[j] / max(1e-20, p[j] + p[0])
    return row["options"][0]["text"], p[0]


def run_job(folder, name, ds, rows, groups, idx, cfg, device):
    spec = dict(
        name=name, size="small", length=256, kind="binary", k=1, epochs=cfg["epochs"], lr=2e-5
    )
    fit, dev = idx["fit"], idx["dev"]
    infer = idx["cal"] + idx["val"]
    weights = None
    if name == "all_candidates":
        spec["k"] = 8
    elif name == "context512":
        spec["length"] = 512
    elif name in ("base", "ru"):
        spec.update(size=name, lr=cfg["large_lr"])
    elif name.startswith("mine"):
        k = int(name[-1])
        infer = [i for i in fit if rows[i]["fold"] == k]
        fit = [i for i in fit if rows[i]["fold"] != k]
        if not infer:
            raise ValueError("Empty mining split")
    elif name == "hard":
        weights = {}
        for k in range(1, 5):
            mined = read(folder / "models" / f"mine{k}" / "done.json")
            for key, probs in mined["probabilities"].items():
                i = int(key)
                assert rows[i]["fold"] == k
                y = int(rows[i]["options"][0]["text"] == ds[i].target)
                if (not y and probs[0] >= 0.8) or (y and probs[0] <= 0.2):
                    weights[i] = cfg["hard_weight"]
        save(folder / "hard_examples.json", weights)
        print("Повышен вес", len(weights))
    elif name.startswith("list"):
        spec.update(kind="list", length=512, k=8)
        if name == "list_best":

            def quality(n):
                return read(folder / (n + "_metrics.json"))["cal_macro"]

            size = max(("base", "ru"), key=quality)
            spec.update(size=size, lr=cfg["large_lr"])
    elif name != "matched":
        raise ValueError(name)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    obj = train(folder, spec, ds, rows, groups, fit, dev, infer, cfg, device, weights)
    if name.startswith("mine"):
        return
    vals = {int(i): p for i, p in obj["probabilities"].items()}
    if name == "all_candidates":
        compare_k(folder, ds, rows, idx, name, vals)
    else:
        ranks = {i: as_rank(rows[i], p, spec["kind"]) for i, p in vals.items()}
        evaluate(
            folder, ds, rows, idx, name, ranks, dict(model=name, k=spec["k"], kind=spec["kind"])
        )

"""One listwise decision over NONE and up to eight buyer spans."""

import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .budget import partition
from .budget_models import extract, restore, score
from .candidates import Candidate, generate
from .data import NONE, load_dialogues, write_submission
from .metrics import exact_macro_f1
from .pair_eval import bootstrap
from .pair_io import read, save
from .stage4_store import Store, digest
from .stage5_model import examples, forward
from .stage5_train import release

MODES = ("plain", "features")
EPOCHS = 4
SMALL_GPU = os.getenv("COMPACT_20GB") == "1"
TRAIN_BATCH = 16
MICRO = 4 if SMALL_GPU else TRAIN_BATCH
INFER = 8 if SMALL_GPU else 16
RANK_BATCH = 8 if SMALL_GPU else 32


def union(ds, spans):
    rows = []
    for d, g, extra in zip(ds, generate(ds, "extended"), spans, strict=True):
        items = {}
        for c in g:
            items.setdefault(
                c.text,
                dict(
                    text=c.text,
                    message_index=c.message_index,
                    start=c.start,
                    end=c.end,
                    source=["regex"],
                    roberta_score=None,
                ),
            )
        for x in extra:
            t = x["text"]
            if t == NONE:
                continue
            c = items.setdefault(t, dict(text=t, source=[], roberta_score=None))
            if c["roberta_score"] is None or c["roberta_score"] < x["score"]:
                c.update({k: x[k] for k in ("message_index", "start", "end")})
                c["roberta_score"] = x["score"]
                if "qa" not in c["source"]:
                    c["source"].append("qa")
        rows.append(list(items.values()))
    return rows


def inputs(ds, rows):
    groups, options = [], []
    for d, g in zip(ds, rows, strict=True):
        cs = []
        for c in g:
            i, a, b, t = (c[k] for k in ("message_index", "start", "end", "text"))
            m = d.messages[i]
            if m.side or not t or t == NONE or not 0 <= a < b <= len(m.text) or m.text[a:b] != t:
                raise ValueError(f"Invalid span in {d.chat_id}")
            cs.append(Candidate(d.row_id, d.chat_id, i, a, b, t, None, "compact"))
        groups.append(cs)
        options.append(dict(options=[dict(index=j, text=c.text) for j, c in enumerate(cs)]))
    return options, groups


def pool(root, weights, label, ds):
    folder = root / label
    folder.mkdir(exist_ok=True)
    file = folder / "pool.json"
    if not file.exists():
        qa = folder / "qa.json"
        if not qa.exists():
            spec, tok, net = restore(weights, "Q1")
            # The cache is private to this experiment, keyed by frozen Q1 SHA.
            info = root / "models/Q1"
            info.mkdir(parents=True, exist_ok=True)
            save(info / "trained.json", read(weights / "models/Q1/trained.json"))
            save(qa, extract(root, ds, spec, tok, net, batch_size=INFER))
            del net, tok
            release()
        rows = union(ds, read(qa))
        spec, tok, net = restore(weights, "R3")
        opts, groups = inputs(ds, rows)
        scores = score(
            ds, opts, groups, dict(spec, k=max(map(len, rows))), tok, net, batch_size=RANK_BATCH
        )
        for g, values in zip(rows, scores, strict=True):
            for c, p in zip(g, values, strict=True):
                c["r3"] = p
            g.sort(key=lambda c: -c["r3"])
        save(file, rows)
        del net, tok
        release()
    return read(file)


def encode(ds, rows, tok, spec):
    rows = [g[:8] for g in rows]
    opts, groups = inputs(ds, rows)
    items = examples(ds, opts, groups, range(len(ds)), tok, spec)
    for x in items:
        g = rows[x["i"]]
        aux = np.zeros((9, 4), dtype=np.float32)
        for j, c in enumerate(g, 1):
            aux[j] = [
                c["r3"],
                np.tanh((c["roberta_score"] or 0.0) / 8),
                "qa" in c["source"],
                "regex" in c["source"],
            ]
        x["aux"] = aux
    return sorted(items, key=lambda x: x["n"])


def logits(net, tok, batch, device, mode):
    s = forward(net, tok, batch, device)
    if mode == "features":
        a = torch.as_tensor(np.stack([x["aux"] for x in batch]), device=device)
        s = s + net.aux(a).squeeze(-1)
    return s


@torch.inference_mode()
def predict(net, tok, items, rows, device, mode):
    net.eval()
    result = [[1.0] for _ in rows]
    j, size = 0, INFER
    while j < len(items):
        batch = items[j : j + size]
        try:
            probs = logits(net, tok, batch, device, mode).softmax(-1).cpu().tolist()
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            size //= 2
            print("L2 inference batch", size, flush=True)
            release()
            continue
        j += len(batch)
        for x, p in zip(batch, probs):
            i = x["i"]
            result[i] = p[: 1 + min(len(rows[i]), 8)]
    return result


def answers(rows, probs):
    pred = []
    for g, p in zip(rows, probs, strict=True):
        opts = [NONE] + [c["text"] for c in g[:8]]
        if not g and not p:
            p = [1.0]
        if len(p) != len(opts) or not np.isfinite(p).all() or min(p) < 0 or abs(sum(p) - 1) > 0.001:
            raise ValueError("Invalid L2 distribution")
        pred.append(opts[int(np.argmax(p))])
    return pred


def configure(net, mode, device):
    net.requires_grad_(False)
    for layer in net.body.encoder.layer[-4:]:
        layer.requires_grad_(True)
    net.head.requires_grad_(True)
    if mode == "features":
        net.aux = torch.nn.Linear(4, 1, bias=False).to(device)
        torch.nn.init.zeros_(net.aux.weight)
    return {k: p for k, p in net.named_parameters() if p.requires_grad}


def backward_batch(net, tok, batch, device, mode, size):
    """Accumulate the mean loss over the actual logical batch, including a short tail."""
    for offset in range(0, len(batch), size):
        part = batch[offset : offset + size]
        scores = logits(net, tok, part, device, mode)
        labels = torch.tensor([x["y"] for x in part], device=device)
        loss = torch.nn.functional.cross_entropy(scores, labels, reduction="sum")
        (loss / len(batch)).backward()


def accumulate(net, tok, batch, device, mode, size, opt):
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            backward_batch(net, tok, batch, device, mode, size)
            return size
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            size //= 2
        # The exception must be out of scope before freeing the failed graph.
        opt.zero_grad(set_to_none=True)
        release()
        print("Retrying whole L2 batch, microbatch", size, flush=True)


def train(root, weights, ds, rows, n, mode, device="cuda", epochs=None):
    final = epochs is not None
    store = Store(root, mode + ("_refit" if final else ""))
    if store.read("trained.json"):
        return
    torch.manual_seed(42)
    spec, tok, net = restore(weights, "L2", device)
    params = configure(net, mode, device)
    items = encode(ds, rows, tok, spec)
    # A missing gold is not an example of a true NONE.
    fit = [x for x in items if x["i"] < n and (x["y"] or ds[x["i"]].target == NONE)]
    dev = [x for x in items if x["i"] >= n]
    opt = torch.optim.AdamW(
        [
            dict(params=[v for k, v in params.items() if not k.startswith("aux.")], lr=5e-6),
            dict(params=[v for k, v in params.items() if k.startswith("aux.")], lr=0.01),
        ]
    )
    micro = MICRO
    history = []
    resume = store.root / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        net.load_state_dict(state["delta"], strict=False)
        opt.load_state_dict(state["opt"])
        history = state["history"]
        micro = state.get("micro", micro)
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["gpu"])
        del state
    for epoch in range(len(history), epochs or EPOCHS):
        start = time.monotonic()
        order = list(range(0, len(fit), TRAIN_BATCH))
        random.Random(42 + epoch).shuffle(order)
        net.train()
        for j in tqdm(order, desc=f"{mode} {epoch + 1}"):
            batch = fit[j : j + TRAIN_BATCH]
            micro = accumulate(net, tok, batch, device, mode, micro, opt)
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
            opt.step()
        m = {}
        if not final:
            probs = predict(net, tok, dev, rows, device, mode)[n:]
            m = exact_macro_f1(ds[n:], answers(rows[n:], probs))
        if final or not history or m["macro_f1"] > max(h["macro_f1"] for h in history):
            store.put("best.pt", lambda p: torch.save(params, p))
        history.append(dict(epoch=epoch + 1, seconds=time.monotonic() - start, **m))
        print(mode, epoch + 1, m.get("macro_f1", "refit"), flush=True)
        store.put(
            "resume.pt",
            lambda p: torch.save(
                dict(
                    delta=params,
                    opt=opt.state_dict(),
                    history=history,
                    rng=torch.get_rng_state(),
                    micro=micro,
                    gpu=torch.cuda.get_rng_state() if device == "cuda" else None,
                ),
                p,
            ),
        )
    best = history[-1] if final else max(history, key=lambda h: h["macro_f1"])
    store.save_json(
        "trained.json",
        dict(history=history, best=best, fit=len(fit), sha=digest(store.root / "best.pt")),
    )
    resume.unlink(missing_ok=True)


def evaluate(root, weights, label, ds, rows, modes, device="cuda"):
    folder = root / label
    folder.mkdir(exist_ok=True)
    spec, tok, net = restore(weights, "L2", device)
    items = encode(ds, rows, tok, spec)
    pred = {}
    for mode in modes:
        if mode != "base":
            # Recreate from frozen L2, then overlay the selected trainable tensors.
            del net
            release()
            _, _, net = restore(weights, "L2", device)
            params = configure(net, mode, device)
            path = root / (mode + "_refit")
            assert digest(path / "best.pt") == read(path / "trained.json")["sha"]
            state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
            assert set(state) == set(params)
            net.load_state_dict(state, strict=False)
            del params, state
        probs = predict(net, tok, items, rows, device, mode)
        save(folder / (mode + ".json"), probs)
        pred[mode] = answers(rows, probs)
    save(folder / "predictions.json", dict(ids=[d.chat_id for d in ds], answers=pred))
    return pred


def report(ds, rows, pred):
    result = {}
    for name, p in pred.items():
        ref = pred["base"]
        result[name] = dict(
            **exact_macro_f1(ds, p),
            ci_vs_base=bootstrap(ds, ref, p, dict(bootstrap=5000), 42),
            fixed=sum(a != d.target == b for d, a, b in zip(ds, ref, p)),
            broken=sum(a == d.target != b for d, a, b in zip(ds, ref, p)),
            false_prices=sum(d.target == NONE != b for d, b in zip(ds, p)),
            missed=sum(d.target != NONE == b for d, b in zip(ds, p)),
        )
    return dict(
        models=result,
        prices=sum(d.target != NONE for d in ds),
        top8=sum(d.target in [c["text"] for c in g[:8]] for d, g in zip(ds, rows)),
        top1=sum(bool(g) and d.target == g[0]["text"] for d, g in zip(ds, rows)),
    )


def run(root, weights):
    inp = root / "inputs"
    tr = load_dialogues(inp / "train.csv", True)
    val = load_dialogues(inp / "val.csv", True)
    idx = partition(tr, val)
    assert idx == read(inp / "split.json")
    ds = [tr[i] for i in idx["meta"] + idx["cal"]]
    n = len(idx["meta"])
    rows = pool(root, weights, "train", ds)
    release()
    for mode in MODES:
        train(root, weights, ds, rows, n, mode)
        release()
        epoch = read(root / mode / "trained.json")["best"]["epoch"]
        train(root, weights, ds, rows, len(ds), mode, epochs=epoch)
        release()
    # Lock both architecture and epoch from train only.
    control = evaluate(root, weights, "cal", ds[n:], rows[n:], ("base",))["base"]
    calibration = {"base": exact_macro_f1(ds[n:], control)["macro_f1"]}
    calibration.update({m: read(root / m / "trained.json")["best"]["macro_f1"] for m in MODES})
    selected = max(calibration, key=calibration.get)
    save(
        root / "selection.json",
        dict(
            mode=selected,
            calibration=calibration,
            rule="argmax",
            epochs={m: read(root / m / "trained.json")["best"]["epoch"] for m in MODES},
        ),
    )
    metrics = {}
    for label in ("val", "live"):
        if label == "val":
            rows = pool(root, weights, label, val)
        else:
            live = read(inp / "live.json")
            assert live["ids"] == [d.chat_id for d in val]
            rows = live["rows"]
        release()
        pred = evaluate(root, weights, label, val, rows, ("base", *MODES))
        if label == "live":
            pred.update(live["answers"])
            pred["archived_L2"] = answers(rows, live["scores"])
        metrics[label] = report(val, rows, pred)
        print(label, {m: r["macro_f1"] for m, r in metrics[label]["models"].items()}, flush=True)
        save(root / "metrics.json", metrics)
    test = load_dialogues(inp / "test.csv", False)
    rows = pool(root, weights, "test", test)
    pred = evaluate(root, weights, "test", test, rows, (selected,))[selected]
    write_submission(root / "answer.csv", test, pred)
    save(
        root / "submission.json",
        dict(rows=len(test), sha=digest(root / "answer.csv"), mode=selected),
    )


if __name__ == "__main__":
    root, weights = map(Path, sys.argv[1:])
    if SMALL_GPU:
        free, total = torch.cuda.mem_get_info()
        cap = min(17 * 2**30, total * 0.90)
        torch.cuda.set_per_process_memory_fraction(cap / total)
        torch.cuda.reset_peak_memory_stats()
        stats = dict(
            device=torch.cuda.get_device_name(),
            free_gib=free / 2**30,
            total_gib=total / 2**30,
            allocator_limit_gib=cap / 2**30,
            microbatch=MICRO,
            effective_batch=TRAIN_BATCH,
            inference=INFER,
        )
        print(stats, flush=True)
    try:
        run(root, weights)
    finally:
        if SMALL_GPU:
            stats.update(
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
            save(root / "vram.json", stats)
            print(stats, flush=True)

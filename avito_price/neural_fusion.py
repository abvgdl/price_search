"""Frozen expert listwise fusion on the original five Pair folds."""

import argparse
import csv
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import NONE, VERTICALS
from .fusion_net import Net
from .metrics import exact_macro_f1
from .pair_ablation import BASE
from .pair_calibration import binary, fit, transform
from .pair_dt_gate import load_inputs
from .pair_eval import bootstrap
from .pair_fusion import crossfit
from .pair_io import save
from .pair_mix import features, sources

SEEDS = (42, 123, 777)
VARIANTS = ("mlp", "sets", "moe", "attn", "sets_cal", "attn_cal")


def representation(pool, ps, raw, mask, truth, d, t, y, train):
    def adjust(p, m, target, idx):
        if train is None:
            return p
        return transform(p, m, fit(p, m, target, idx, "bias"))

    def binprob(p, target, idx):
        return adjust(binary(p), np.ones((len(p), 2), bool), binary(target).astype(bool), idx)[:, 1]

    n = len(mask)
    p0 = binprob(np.array([r["p"] for r in pool]), truth, train)
    pd = binprob(d, truth, train)
    m = mask.copy()
    m[:, 0] = False
    take = np.zeros(n, bool)
    if train is not None:
        take[train] = True
    pt = np.zeros_like(t)
    pt[m] = binprob(t[m], y[m], np.where(take[np.where(m)[0]])[0])

    def spread(p):
        result = m * (p / np.maximum(1, m.sum(1)))[:, None]
        result[:, 0] = 1 - result.sum(1)
        return result

    experts = {k: adjust(p, mask, y, train) for k, p in ps.items() if k != "presence"}
    experts["presence"] = spread(p0)
    experts["D1"] = spread(pd)
    q = pt.copy()
    q[:, 0] = np.prod(1 - pt, axis=1)
    experts["T2"] = q / q.sum(1, keepdims=True).clip(1e-30)
    # Symmetric features do not encode arbitrary candidate positions.
    cols = [
        np.broadcast_to(np.arange(9) == 0, mask.shape),
        m.sum(1)[:, None],
        pt,
        pd[:, None],
        p0[:, None],
    ]
    cols.extend(np.array([r["v"] == v for r in pool])[:, None] for v in VERTICALS)
    for src in ["qa", "regex"]:
        arr = np.zeros_like(d[:, None] * mask)
        for i, r in enumerate(pool):
            for j, c in enumerate(r["pool"], 1):
                arr[i, j] = src in c["source"]
        cols.append(arr)
    for k, p in experts.items():
        logp = np.log(p.clip(1e-8))
        best = np.sort(p, axis=1)
        cols.extend(
            [
                p,
                logp,
                p[:, :1],
                p == p.max(1, keepdims=True),
                (best[:, -1] - best[:, -2])[:, None],
                -(p * logp).sum(1, keepdims=True),
            ]
        )
        if k in raw and k != "presence":
            cols.append(raw[k])
    probs = np.stack(list(experts.values()), -1)
    assert np.allclose(probs.sum(1), 1)
    X = np.stack([np.broadcast_to(c, mask.shape) for c in cols], -1)
    return X.astype("f"), probs.astype("f")


def normalized(x, m, idx):
    rows = x[idx][m[idx]]
    mean, std = rows.mean(0), rows.std(0).clip(1e-4)
    return np.clip((x - mean) / std, -8, 8) * m[..., None], mean, std


def learn(kind, seed, train, dev, X, mask, ps, y, epochs=30):
    x, mean, std = normalized(X, mask, train)
    model = Net(kind, x.shape[-1], ps.shape[-1], seed)
    state = {}
    history = []
    step = 0
    best = 0
    for ep in range(epochs):
        order = model.rng.permutation(train)
        for i in range(0, len(order), 256):
            b = order[i : i + 256]
            _, back = model.forward(x[b], mask[b], ps[b], True)
            back(y[b])
            step += 1
            model.update(step, state)
        if dev is not None:
            p, _ = model.forward(x[dev], mask[dev], ps[dev])
            loss = float(-np.log(p[y[dev]].clip(1e-30)).mean())
            if not np.isfinite(loss):
                raise ValueError("Non-finite dev loss")
            history.append(loss)
            if loss < history[best] - 1e-5:
                best = ep
            if ep - best >= 4:
                break
    return model, mean, std, best + 1, history


def run(data, report, out, side):
    start = time.monotonic()
    ds, pool, folds, parts, ref, mask, t, v, y, d = load_inputs(data, report)
    truth = np.array([a.target != NONE for a in ds])
    usable = y.any(1) & mask[:, 1]
    out.mkdir(exist_ok=True, parents=True)
    llm = side == "Pair"
    cfg = dict(
        variant="full",
        qwen=dict(enabled=llm),
        tlite=dict(enabled=llm),
        shots=["zero"],
        qa=dict(enabled=True),
        cat=True,
        presence=True,
        e5=False,
    )
    ps, raw = sources(data, pool, cfg)
    names = BASE if llm else BASE[2:]
    assert set(ps) == set(names)

    def decode(p):
        return [row["opts"][i] for row, i in zip(pool, p.argmax(1))]

    control = crossfit(features(pool, ps, raw, names, mask), mask, y, parts)
    if llm:
        assert decode(control) == [a["Pair"] for a in ref]
    print(side, exact_macro_f1(ds, decode(control))["macro_f1"], flush=True)
    base = representation(pool, ps, raw, mask, truth, d, t, y, None)
    np.savez_compressed(out / (side + "_base.npz"), p=control)

    # Each training row receives calibration from other groups only.
    @lru_cache(None)
    def calibrated(skip):
        fit_ids = np.array(
            sorted(
                set(range(len(ds)))
                - set(folds["excluded"])
                - set(i for k in skip for i in parts[k][1])
            )
        )
        return representation(pool, ps, raw, mask, truth, d, t, y, fit_ids)

    def inputs(skip):
        x, p = [a.copy() for a in calibrated(skip)]
        for k, (_, held) in enumerate(parts):
            if k not in skip:
                a, b = calibrated(skip | {k})
                x[held], p[held] = a[held], b[held]
        return x, p

    for k, (tr, te) in enumerate(parts):
        j = (k + 1) % 5
        dev = np.intersect1d(tr, parts[j][1])
        train = np.setdiff1d(tr, dev)
        train, dev, full = [a[usable[a]] for a in (train, dev, np.array(tr))]
        for cal in (False, True):
            stop_data = inputs(frozenset([k, j])) if cal else base
            full_data = inputs(frozenset([k])) if cal else base
            for tag in VARIANTS:
                if tag.endswith("_cal") != cal:
                    continue
                kind = tag.split("_")[0]
                for seed in SEEDS:
                    file = out / f"{side}_{tag}_{k}_{seed}.npz"
                    if file.exists():
                        continue
                    _, _, _, best, history = learn(
                        kind, seed, train, dev, stop_data[0], mask, stop_data[1], y
                    )
                    model, mean, std, _, _ = learn(
                        kind, seed, full, None, full_data[0], mask, full_data[1], y, best
                    )
                    features_test = (
                        np.clip((full_data[0][te] - mean) / std, -8, 8) * mask[te, :, None]
                    )
                    p, _ = model.forward(features_test, mask[te], full_data[1][te])
                    assert (
                        np.isfinite(p).all() and np.allclose(p.sum(1), 1) and not p[~mask[te]].any()
                    )
                    tmp = file.with_suffix(".partial.npz")
                    np.savez_compressed(
                        tmp,
                        p=p,
                        idx=te,
                        mean=mean,
                        std=std,
                        best=best,
                        history=history,
                        **model.params,
                    )
                    tmp.replace(file)
                print(side, k, tag, round(time.monotonic() - start, 1), flush=True)
    summarize(ds, pool, parts, mask, y, out, side, control)


def summarize(ds, pool, parts, mask, y, out, side, control):
    def decode(ids):
        return [r["opts"][i] for r, i in zip(pool, ids)]

    ref = decode(control.argmax(1))
    preds = {}
    rows = []
    for tag in ("base",) + VARIANTS:
        runs = []
        epochs = []
        if tag == "base":
            runs = [control]
        else:
            for seed in SEEDS:
                s = np.zeros_like(control)
                for k, (_, te) in enumerate(parts):
                    with np.load(out / f"{side}_{tag}_{k}_{seed}.npz") as z:
                        assert np.array_equal(te, z["idx"])
                        s[te] = z["p"]
                        epochs.append(int(z["best"]))
                runs.append(s)
        p = np.mean(runs, axis=0)
        ans = decode(p.argmax(1))
        preds[tag] = ans
        best = decode(np.where(mask[:, 1], 1 + p[:, 1:].argmax(1), 0))
        m = exact_macro_f1(ds, ans)
        ci = bootstrap(ds, ref, ans, dict(bootstrap=10000), 42)
        row = dict(
            model=side + "_" + tag,
            macro=m["macro_f1"],
            **{v: m["by_vertical"][v]["f1"] for v in VERTICALS},
            delta=m["macro_f1"] - exact_macro_f1(ds, ref)["macro_f1"],
            low=ci[0],
            high=ci[1],
            fixed=sum(a != d.target == b for a, b, d in zip(ref, ans, ds)),
            broken=sum(a == d.target != b for a, b, d in zip(ref, ans, ds)),
            top=sum(a == d.target != NONE for a, d in zip(best, ds)),
            false=sum(a != NONE == d.target for a, d in zip(ans, ds)),
            miss=sum(a == NONE != d.target for a, d in zip(ans, ds)),
            wrong=sum(a != NONE and d.target not in (NONE, a) for a, d in zip(ans, ds)),
            epoch=float(np.median(epochs)) if epochs else 0,
        )
        for seed, s in zip(SEEDS, runs):
            row[str(seed)] = exact_macro_f1(ds, decode(s.argmax(1)))["macro_f1"]
        rows.append(row)
    with (out / (side + ".csv")).open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[-1]))
        w.writeheader()
        w.writerows(rows)
    save(out / (side + ".json"), preds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("data", "report", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--side", choices=["Pair", "NoLLM"], required=True)
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))

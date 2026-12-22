"""Calibrate frozen expert and cross-fitted Pair probabilities before deciding on NONE."""

import argparse
import csv
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import NONE, VERTICALS
from .metrics import exact_macro_f1
from .pair_ablation import BASE
from .pair_dt_gate import design, load_inputs
from .pair_eval import bootstrap
from .pair_fusion import crossfit
from .pair_io import save
from .pair_mix import features, sources

MODES = ("raw", "temp", "bias")
CUTS = (0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65, 0.3, 0.7, 0.25, 0.75, 0.2, 0.8)


def transform(p, mask, params):
    # Multiplying log probabilities by a positive slope preserves candidate order.
    z = np.log(np.maximum(p, 1e-30)) * params[0]
    z[:, 0] += params[1]
    return softmax(np.where(mask, z, -np.inf), axis=1)


def fit(p, mask, y, idx, mode):
    if mode == "raw":
        return [1.0, 0.0]
    idx = idx[y[idx].any(1) & (mask[idx].sum(1) > 1)]
    x = np.log(np.maximum(p[idx], 1e-30))
    targets = y[idx].astype(float)
    valid = mask[idx]

    def loss(ab):
        z = ab[0] * x
        z[:, 0] += ab[1]
        logp = z - logsumexp(np.where(valid, z, -np.inf), axis=1, keepdims=True)
        err = np.exp(np.where(valid, logp, -np.inf)) - targets
        return -(logp * targets).sum() / len(idx), np.array(
            [(err * x).sum(), err[:, 0].sum()]
        ) / len(idx)

    opt = minimize(
        loss,
        [1.0, 0.0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.02, 10), (-12, 12) if mode == "bias" else (0, 0)],
    )
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x.tolist()


def binary(p):
    return np.column_stack([1 - p.astype(float), p])


def quality(p, y):
    ok = y.any(1)
    p, y = p[ok], y[ok]
    conf = p.max(1)
    correct = y[np.arange(len(p)), p.argmax(1)]
    ece = np.abs(
        np.bincount(np.minimum((conf * 10).astype(int), 9), weights=correct.astype(float) - conf)
    ).sum() / len(p)
    return dict(
        n=len(p),
        nll=float(-np.log(np.maximum(p[y], 1e-30)).mean()),
        brier=float(((p - y) ** 2).sum(1).mean()),
        ece=float(ece),
    )


def run(data, report, out):
    start = time.monotonic()
    ds, pool, folds, parts, ref, mask, t, v, y, d = load_inputs(data, report)
    out.mkdir(parents=True, exist_ok=True)
    pred, diag, params, arrays = {}, {}, {}, {}
    n = len(ds)
    valid = mask[:, 1]
    tmask = mask.copy()
    tmask[:, 0] = False
    truth = np.array([a.target != NONE for a in ds])

    def decode(ids):
        return [r["opts"][j] for r, j in zip(pool, ids)]

    for llm in (True, False):
        name = "Pair" if llm else "NoLLM"
        cfg = dict(
            variant="full",
            qwen=dict(enabled=llm),
            tlite=dict(enabled=llm),
            shots=["zero"],
            cat=True,
            qa=dict(enabled=True),
            presence=True,
            e5=False,
        )
        ps, raw = sources(data, pool, cfg)
        names = BASE if llm else BASE[2:]
        assert set(names) == set(ps)
        x = features(pool, ps, raw, names, mask)
        assert np.isfinite(x).all()

        @lru_cache(None)
        def partition(skip):
            held = np.array(sorted(i for k in skip for i in parts[k][1]))
            train = np.array(sorted(set(range(n)) - set(held) - set(folds["excluded"])))
            assert not {pool[i]["group"] for i in train}.intersection(
                pool[i]["group"] for i in held
            )
            return train, held

        @lru_cache(None)
        def score(skip):
            return crossfit(x, mask, y, [partition(skip)])

        def join(skip, j):
            return skip | frozenset([j])

        for mode in MODES:
            prefix = name + "_" + mode
            print(prefix, flush=True)
            oof = {}

            @lru_cache(None)
            def block(skip):
                train, held = partition(skip)
                outer = len(skip) == 1
                pars = {}

                def cal(k, p, m, labels, idx, eval_p=None):
                    pars[k] = fit(p, m, labels, idx, mode)
                    q = transform(p if eval_p is None else eval_p, m, pars[k])
                    if outer:
                        oof.setdefault(k, np.zeros_like(q))[held] = q[held]
                    return q

                # Calibrator for the stacked scores sees only out-of-fold ranker predictions.
                inner = np.zeros_like(t)
                for j, (_, h) in enumerate(parts):
                    if j not in skip:
                        inner[h] = score(join(skip, j))[h]
                s = cal("stack", inner, mask, y, train, score(skip))
                calibrated = {
                    k: cal(k, p, mask, y, train) for k, p in ps.items() if k != "presence"
                }

                def binary_cal(k, p, labels, idx):
                    return cal(
                        k, binary(p), np.ones((n, 2), bool), binary(labels).astype(bool), idx
                    )[:, 1]

                prior = binary_cal("tfidf", np.array([r["p"] for r in pool]), truth, train)
                prior[~valid] = 0
                calibrated["presence"] = np.where(
                    mask, (prior / np.maximum(1, tmask.sum(1)))[:, None], 0.0
                )
                calibrated["presence"][:, 0] = 1 - prior
                dc = binary_cal("D1", d, truth, train)
                tc = np.zeros_like(t)
                train_mask = np.zeros(n, bool)
                train_mask[train] = True
                idx = np.where(train_mask[np.where(tmask)[0]])[0]
                tm = np.ones((tmask.sum(), 2), bool)
                pars["T2"] = fit(binary(t[tmask]), tm, binary(y[tmask]).astype(bool), idx, mode)
                tc[tmask] = transform(binary(t[tmask]), tm, pars["T2"])[:, 1]
                if outer:
                    oof.setdefault("T2", np.zeros_like(t))[held] = tc[held]
                    params[prefix + str(next(iter(skip)))] = pars
                # Use original top index even in a floating point tie.
                top, X = design(s, calibrated, mask, v, dc, tc)
                original = 1 + score(skip)[held, 1:].argmax(1)
                assert np.all((top[held] == original) | ~valid[held]) and np.isfinite(X).all()
                return top, X

            def gate(skip, algo):
                rows, labels = [], []
                for j, (_, h) in enumerate(parts):
                    if j in skip:
                        continue
                    ids, X = block(join(skip, j))
                    idx = np.array([i for i in h if i not in folds["excluded"] and valid[i]])
                    rows.append(X[idx])
                    labels.append(y[idx, ids[idx]])
                model = (
                    make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
                    if algo == "lr"
                    else CatBoostClassifier(
                        iterations=160,
                        depth=4,
                        learning_rate=0.06,
                        random_seed=42,
                        thread_count=3,
                        verbose=False,
                        allow_writing_files=False,
                    )
                )
                model.fit(np.vstack(rows), np.concatenate(labels).astype(int))
                return model

            top = np.zeros(n, int)
            for k, (_, h) in enumerate(parts):
                top[h] = block(frozenset([k]))[0][h]
            pred[prefix] = decode(oof["stack"].argmax(1))
            if llm and mode == "raw":
                assert pred[prefix] == [r["Pair"] for r in ref]
            arrays[prefix] = oof["stack"]
            diag[prefix] = {
                k: quality(binary(p[tmask]), binary(y[tmask]).astype(bool))
                if k == "T2"
                else quality(p, binary(truth).astype(bool) if k in ("D1", "tfidf") else y)
                for k, p in oof.items()
            }
            for algo in ("lr", "cat"):
                probs = np.zeros(n)
                cuts = np.zeros(n)
                for k, (train, test) in enumerate(parts):
                    skip = frozenset([k])
                    ip = np.zeros(n)
                    itop = np.zeros(n, int)
                    for j, (_, h) in enumerate(parts):
                        if k == j:
                            continue
                        other = join(skip, j)
                        ids, X = block(other)
                        itop[h] = ids[h]
                        ip[h] = gate(other, algo).predict_proba(X[h])[:, 1]
                    train = np.array(train)

                    def objective(c):
                        emit = (ip >= c) & valid
                        correct = emit & y[np.arange(n), itop]
                        return (
                            sum(
                                2 * correct[ix].sum() / max(1, truth[ix].sum() + emit[ix].sum())
                                for ix in [train[v[train] == vv] for vv in VERTICALS]
                            )
                            / 4
                        )

                    cuts[test] = max(CUTS, key=objective)
                    probs[test] = gate(skip, algo).predict_proba(block(skip)[1][test])[:, 1]
                probs[~valid] = 0
                assert np.isfinite(probs).all()
                tag = prefix + "_" + algo
                arrays[tag] = probs
                arrays[tag + "_cut"] = cuts
                pred[tag] = decode(np.where(probs >= cuts, top, 0))
                pred[tag + "_fixed"] = decode(np.where(probs >= 0.5, top, 0))
                print(
                    tag,
                    exact_macro_f1(ds, pred[tag])["macro_f1"],
                    round(time.monotonic() - start),
                    flush=True,
                )
            block.cache_clear()
        score.cache_clear()
        partition.cache_clear()
    save(out / "params.json", params)
    save(out / "calibration.json", diag)
    save(out / "oof.json", pred)
    np.savez_compressed(out / "scores.npz", **arrays)
    summarize(ds, pred, out)


def summarize(ds, pred, out):
    rows = []
    for key, p in pred.items():
        base, mode, *rest = key.split("_")
        ctrl = pred[base + "_raw"]
        ref = pred["_".join([base, "raw", *rest])]
        m = exact_macro_f1(ds, p)
        row = dict(
            model=key, macro=m["macro_f1"], **{k: r["f1"] for k, r in m["by_vertical"].items()}
        )
        for name, b in [("control", ctrl), ("uncalibrated", ref)]:
            row[name] = row["macro"] - exact_macro_f1(ds, b)["macro_f1"]
            row[name + "_low"], row[name + "_high"] = bootstrap(ds, b, p, dict(bootstrap=10000), 42)
        row.update(
            fixed=sum(a != d.target == c for d, a, c in zip(ds, ctrl, p)),
            broken=sum(a == d.target != c for d, a, c in zip(ds, ctrl, p)),
            false=sum(d.target == NONE != c for d, c in zip(ds, p)),
            miss=sum(d.target != NONE == c for d, c in zip(ds, p)),
        )
        rows.append(row)
    with (out / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["data", "report", "out"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))

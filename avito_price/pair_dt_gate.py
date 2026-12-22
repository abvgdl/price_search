"""Nested grouped validation of the exact top-price gate with and without decoders."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import NONE, VERTICALS, load_dialogues
from .metrics import exact_macro_f1
from .pair_ablation import BASE, splits_for
from .pair_eval import bootstrap
from .pair_fusion import crossfit
from .pair_io import group, read, save
from .pair_mix import features, sources
from .stage4_store import digest


def design(scores, ps, mask, vertical, d, t):
    assert np.isfinite(scores).all() and np.isfinite(t).all() and np.isfinite(d).all()
    i = np.arange(len(mask))
    top = 1 + scores[:, 1:].argmax(1)
    top[~mask[:, 1]] = 0
    best = scores[i, top]
    cols = [
        best,
        scores[:, 0],
        best - scores[:, 0],
        best - np.sort(scores[:, 1:], axis=1)[:, -2],
        mask.sum(1) - 1,
        d,
        t[i, top],
        t.max(1),
        d * t[i, top],
    ]
    cols.extend(vertical == v for v in VERTICALS)
    votes = []
    for name, p in ps.items():
        cols.extend([p[i, top], p[:, 0], p[i, top] - p[:, 0]])
        if name != "presence":
            votes.append(p.argmax(1) == top)
    cols.append(np.sum(votes, axis=0))
    return top, np.column_stack(cols)


def load_inputs(data, report):
    ds = load_dialogues(data / "val.csv", True)
    pool = read(data / "pool.json")
    folds = read(data / "folds.json")
    parts = list(splits_for(pool, folds))
    with ZipFile(report) as z:
        manifest = json.loads(z.read("run.json"))
        for f in ["val.csv", "pool.json", "folds.json", "qwen_zero.json", "tlite_zero.json"]:
            assert digest(data / f) == manifest["inputs"][f]
        d = np.array(json.loads(z.read("D1/probabilities.json")))
        flat = json.loads(z.read("T2/probabilities.json"))
        ref = list(csv.DictReader(io.StringIO(z.read("oof.csv").decode())))
    assert len(ds) == len(pool) == len(ref) == len(d)
    for r, a, b in zip(pool, ds, ref):
        assert (
            r["id"] == a.chat_id == b["chat_id"]
            and group(a) == r["group"]
            and a.target == b["target"]
        )
        assert [c["text"] for c in r["pool"]] == r["opts"][1:]
        r["v"] = a.vertical
    mask = np.arange(9) < np.array([len(r["opts"]) for r in pool])[:, None]
    t = np.zeros(mask.shape)
    t[:, 1:][mask[:, 1:]] = flat
    v = np.array([a.vertical for a in ds])
    y = np.zeros_like(mask)
    for i, (r, a) in enumerate(zip(pool, ds)):
        if a.target in r["opts"]:
            y[i, r["opts"].index(a.target)] = True
    return ds, pool, folds, parts, ref, mask, t, v, y, d


def run(data, report, out, algo):
    ds, pool, folds, parts, ref, mask, t, v, y, d = load_inputs(data, report)
    out.mkdir(exist_ok=True, parents=True)
    preds = {}

    def decode(ids):
        return [r["opts"][j] for r, j in zip(pool, ids)]

    for llm in [True, False]:
        name = "Pair" if llm else "NoLLM"
        enabled = dict(enabled=llm)
        cfg = dict(
            variant="full",
            qwen=enabled,
            tlite=enabled,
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
        scores = crossfit(x, mask, y, parts)
        preds[name] = decode(scores.argmax(1))
        if llm:
            assert preds[name] == [r["Pair"] for r in ref]
        top, test_x = design(scores, ps, mask, v, d, t)
        print(name, exact_macro_f1(ds, preds[name])["macro_f1"], flush=True)
        proba = np.zeros(len(ds))
        thresholds = np.zeros(len(ds))
        chosen = []
        cache = {}

        # Cache scores by the set of withheld folds. Never include the outer
        # evaluation fold when constructing gate labels or tuning cutoffs.
        def withheld(skip):
            key = tuple(sorted(skip))
            if key not in cache:
                held = sorted(i for k in key for i in parts[k][1])
                fit = sorted(set(range(len(ds))) - set(held) - set(folds["excluded"]))
                assert not {pool[i]["group"] for i in fit}.intersection(
                    pool[i]["group"] for i in held
                )
                s = crossfit(x, mask, y, [(fit, held)])
                cache[key] = design(s, ps, mask, v, d, t)
            return cache[key]

        def fit_gate(skip):
            rows, labels = [], []
            for j, (_, held) in enumerate(parts):
                if j in skip:
                    continue
                ids, X = withheld(skip | {j})
                idx = np.array([i for i in held if i not in folds["excluded"] and mask[i, 1]])
                rows.append(X[idx])
                labels.append(y[idx, ids[idx]])
            if algo == "lr":
                model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
            else:
                from catboost import CatBoostClassifier

                model = CatBoostClassifier(
                    iterations=160,
                    depth=4,
                    learning_rate=0.06,
                    random_seed=42,
                    thread_count=3,
                    verbose=False,
                    allow_writing_files=False,
                )
            model.fit(np.vstack(rows), np.concatenate(labels).astype(int))
            return model

        for k, (train, test) in enumerate(parts):
            inner_p = np.zeros(len(ds))
            inner_top = np.zeros(len(ds), dtype=int)
            for j, (_, held) in enumerate(parts):
                if j == k:
                    continue
                ids, X = withheld({k, j})
                inner_top[held] = ids[held]
                inner_p[held] = fit_gate({k, j}).predict_proba(X[held])[:, 1]
            train_ds = [ds[i] for i in train]

            def objective(cut):
                ans = [pool[i]["opts"][inner_top[i]] if inner_p[i] >= cut else NONE for i in train]
                return exact_macro_f1(train_ds, ans)["macro_f1"]

            cut = max(
                [0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65, 0.3, 0.7, 0.25, 0.75, 0.2, 0.8],
                key=objective,
            )
            chosen.append(cut)
            thresholds[test] = cut
            proba[test] = fit_gate({k}).predict_proba(test_x[test])[:, 1]
        assert np.isfinite(proba).all() and np.all(thresholds > 0)
        proba[~mask[:, 1]] = 0
        print(name, "thresholds", chosen, flush=True)
        np.savez_compressed(
            out / (name + "_" + algo + ".npz"), top=top, p=proba, thresholds=thresholds
        )
        preds[f"{name}_{algo}_tuned"] = decode(np.where(proba >= thresholds, top, 0))
        for cut in [0.5, 0.45]:
            preds[f"{name}_{algo}_{cut}"] = decode(np.where(proba >= cut, top, 0))
    result = {}
    for key, p in preds.items():
        baseline = preds[key.split("_")[0]]
        stats = exact_macro_f1(ds, p)

        def errors(vv):
            rows = [
                (a.target, b, c) for a, b, c in zip(ds, baseline, p) if not vv or a.vertical == vv
            ]
            return dict(
                fixed=sum(b != a == c for a, b, c in rows),
                broken=sum(b == a != c for a, b, c in rows),
                false=sum(a == NONE != c for a, b, c in rows),
                miss=sum(a != NONE == c for a, b, c in rows),
                wrong=sum(a != NONE and c not in [a, NONE] for a, b, c in rows),
            )

        stats.update(
            fold_f1=[
                exact_macro_f1([ds[i] for i in h], [p[i] for i in h])["macro_f1"] for _, h in parts
            ],
            all=errors(None),
            services=errors("Services"),
            ci=bootstrap(ds, baseline, p, dict(bootstrap=10000), 42),
            vs_pair=bootstrap(ds, preds["Pair"], p, dict(bootstrap=10000), 42),
        )
        result[key] = stats
        print(
            key,
            *[
                round(a, 5)
                for a in [stats["macro_f1"]] + [b["f1"] for b in stats["by_vertical"].values()]
            ],
            stats["all"],
            stats["services"],
            np.round(stats["ci"], 5),
            flush=True,
        )
    save(out / (algo + ".json"), result)
    save(out / (algo + "_oof.json"), preds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "report", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--algo", choices=["lr", "cat"], default="lr")
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))

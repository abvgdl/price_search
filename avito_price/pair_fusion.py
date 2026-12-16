"""Re-fit Pair with aligned Stage 5 scores. No learner sees its evaluation labels."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import NONE, VERTICALS, load_dialogues
from .metrics import exact_macro_f1
from .pair_ablation import BASE, splits_for
from .pair_eval import bootstrap
from .pair_io import group, save
from .pair_mix import features, sources
from .stage4_store import digest

# Each individual ablation is evaluated against the unchanged Pair feature matrix.
BLOCKS = {
    "Pair": (),
    "Presence": ("P3",),
    "Rank": ("R3",),
    "RankPresence": ("R3", "P3"),
    "List": ("L2",),
    "QA": ("Q1", "Q2"),
    "Few": ("few",),
    "Core": ("R3", "P3", "L2", "Q2"),
    "Full": ("R3", "P3", "L2", "Q1", "Q2", "V2", "P2"),
    "FullFew": ("R3", "P3", "L2", "Q1", "Q2", "V2", "P2", "few"),
}


def aligned(pool, rows, values, kind):
    """Match literal text, never the numerical value or position in the other list."""
    out = np.zeros((len(pool), 9))
    present = np.zeros_like(out, dtype=bool)
    for i, (r, g, s) in enumerate(zip(pool, rows, values, strict=True)):
        if kind.startswith("P"):
            assert len(s) == 1
            out[i, 0], out[i, 1:] = 1 - s[0], s[0]
            present[i, :] = True
            continue
        if kind.startswith("L") and s:
            out[i, 0], present[i, 0] = s[0], True
            s = s[1:]
        mapping = {c["text"]: p for c, p in zip(g, s, strict=True)}
        if len(mapping) != len(g):
            raise ValueError("Ambiguous Stage 5 candidate")
        for j, t in enumerate(r["opts"][1:], 1):
            if t in mapping:
                out[i, j], present[i, j] = mapping[t], True
    if not np.isfinite(out).all() or out.min() < 0 or out.max() > 1:
        raise ValueError("Invalid score")
    return out, present


def block(mask, values, present, kind):
    seen = mask & present
    scores = np.where(seen, values, 0.0)
    logits = np.where(seen, logit(np.clip(values, 0.0001, 0.9999)), 0.0)
    if kind.startswith("P"):
        return np.column_stack((scores[mask], logits[mask]))
    head = scores[:, 1:].max(1)
    null = np.arange(9)[None, :] == 0
    cols = [
        scores,
        logits,
        seen,
        (scores == head[:, None]) & seen & ~null,
        null * head[:, None],
        null * logit(np.clip(head[:, None], 0.0001, 0.9999)),
    ]
    return np.column_stack([x[mask] for x in cols])


def design(folder, stage, ds):
    def get(z, k):
        return json.loads(z.read(k + ".json"))

    with ZipFile(folder) as pair, ZipFile(stage) as extra:
        pool = get(pair, "val/full/pool")
        assert (
            [d.chat_id for d in ds] == [r["id"] for r in pool] == get(extra, "predictions")["ids"]
        )
        assert all(
            group(d) == r["group"] and d.target == r["target"] and d.vertical == r["v"]
            for d, r in zip(ds, pool)
        )
        splits = list(splits_for(pool, get(pair, "val/full/folds")))
        cfg = get(pair, "val/full/config")["config"]
        with TemporaryDirectory() as tmp:
            for model in ("qwen", "tlite"):
                for shot in cfg["shots"]:
                    tag = model + "_" + shot
                    save(Path(tmp) / (tag + ".json"), get(pair, "val/full/" + tag))
            ps, raw = sources(Path(tmp), pool, cfg)
        mask = np.arange(9)[None, :] < np.array([len(r["opts"]) for r in pool])[:, None]
        ref = get(pair, "val/full/predictions")["answers"]["A4:" + "+".join(BASE)]
        base = features(pool, ps, raw, BASE, mask)
        blocks = {
            "few": np.column_stack([block(mask, ps[k], mask, k) for k in ("qwen_few", "tlite_few")])
        }
        rows = get(extra, "val_pool")
        assert len(rows) == len(ds)
        for d, g in zip(ds, rows):
            for c in g:
                m = d.messages[c["message_index"]]
                assert not m.side and m.text[c["start"] : c["end"]] == c["text"]
        n = len(ds)
        split = get(extra, "split")
        for k in BLOCKS["Full"]:
            if k.startswith("Q"):
                scores = [[c["scores"][k] for c in g] for g in rows]
            else:
                values = get(extra, k + "_scores")
                assert len(values) == n + len(split["meta"]) + len(split["cal"])
                scores = values[-n:]
            a, b = aligned(pool, rows, scores, k)
            blocks[k] = block(mask, a, b, k)
        matched = sum(len(set(r["opts"][1:]) & {c["text"] for c in g}) for r, g in zip(pool, rows))
        print("Matched", matched, "of", int(mask.sum()) - n)
        # Use the original Stage 5 pool when looking for disagreement, even
        # if a particular text is not available to the final chooser.
        rank = [
            g[np.argmax(v)]["text"] if g else NONE
            for g, v in zip(rows, get(extra, "R3_scores")[-n:], strict=True)
        ]
        joint = [
            ([NONE] + [c["text"] for c in g])[np.argmax(v)] if g else NONE
            for g, v in zip(rows, get(extra, "L2_scores")[-n:], strict=True)
        ]
        presence = np.ravel(get(extra, "P3_scores")[-n:])
        cut = get(extra, "diagnostics")["P3"]["cut"]
    return pool, splits, mask, ref, base, blocks, (rank, joint, presence, cut)


def review(answers, signals):
    rank, joint, presence, cut = signals
    price = np.asarray(answers) != NONE
    a = (presence >= cut) != price
    b = price & (np.asarray(rank) != answers)
    c = np.asarray(joint) != answers
    return (a | b) & c


def stability(ds, pool, splits, base, extended, mask, y, signals):
    from sklearn.model_selection import StratifiedGroupKFold

    excluded = set(range(len(ds))) - set(splits[0][0]) - set(splits[0][1])
    groups = [r["group"] for r in pool]
    strata = [2 * VERTICALS.index(d.vertical) + int(d.target != NONE) for d in ds]
    result = []
    for seed in [11, 23, 37, 53, 71]:
        kfold = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        parts = [
            (sorted(set(fit) - excluded), held) for fit, held in kfold.split(groups, strata, groups)
        ]

        def predict(x):
            p = crossfit(x, mask, y, parts)
            return [r["opts"][j] for r, j in zip(pool, p.argmax(1))]

        ref = predict(base)
        alt = predict(extended)
        selected = review(ref, signals)
        cascade = np.where(selected, alt, ref)

        def f(pred):
            return exact_macro_f1(ds, pred)["macro_f1"]

        result.append(
            dict(
                seed=seed,
                pair=f(ref),
                full=f(alt),
                review=f(cascade),
                delta=f(cascade) - f(ref),
                calls=int(selected.sum()),
            )
        )
    return result


def choice(x, mask, labels, train, test):
    """One conditional softmax per dialogue. Only train on choices present in the menu."""
    usable = train & ((labels.sum(1) == 1) & (mask.sum(1) > 1))
    fit = mask & usable[:, None]
    scaler = StandardScaler().fit(x[fit[mask]])
    a = scaler.transform(x[fit[mask]])
    m = mask[usable]
    y = labels[usable]

    def objective(w):
        s = np.full(m.shape, -np.inf)
        s[m] = a @ w
        loss = logsumexp(s, axis=1).sum() - s[y].sum()
        grad = (softmax(s, axis=1) - y)[m] @ a
        return loss + w @ w, grad + 2 * w

    opt = minimize(
        objective, np.zeros(a.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 400}
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    s = np.full(mask[test].shape, -np.inf)
    s[mask[test]] = scaler.transform(x[test[np.where(mask)[0]]]) @ opt.x
    return softmax(s, axis=1)


def crossfit(x, mask, y, splits, joint=False):
    ids = np.where(mask)[0]
    out = np.zeros(mask.shape)
    for fit, held in splits:
        train = np.zeros(len(mask), bool)
        test = np.zeros_like(train)
        train[fit], test[held] = True, True
        if joint:
            out[test] = choice(x, mask, y, train, test)
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=800))
            model.fit(x[train[ids]], y[mask][train[ids]].astype(int))
            out[mask & test[:, None]] = model.predict_proba(x[test[ids]])[:, 1]
    return out / np.maximum(out.sum(1, keepdims=True), 1e-20)


def analyze(ds, pool, splits, ref, preds, output):
    results = {}
    base = exact_macro_f1(ds, ref)["macro_f1"]
    for name, p in preds.items():
        m = exact_macro_f1(ds, p)
        m["delta"] = m["macro_f1"] - base
        m["ci"] = bootstrap(ds, ref, p, dict(bootstrap=5000), 42)
        m["fixed"] = sum(a != d.target == b for d, a, b in zip(ds, ref, p))
        m["broken"] = sum(a == d.target != b for d, a, b in zip(ds, ref, p))
        m["false"] = sum(d.target == NONE != b for d, b in zip(ds, p))
        m["missing"] = sum(d.target != NONE == b for d, b in zip(ds, p))
        m["wrong"] = sum(d.target != NONE and b not in (NONE, d.target) for d, b in zip(ds, p))
        m["folds"] = []
        for _, ix in splits:

            def f(a):
                return exact_macro_f1([ds[i] for i in ix], [a[i] for i in ix])["macro_f1"]

            m["folds"].append(f(p) - f(ref))
        results[name] = m
    save(output / "metrics.json", results)
    save(output / "predictions.json", dict(ids=[d.chat_id for d in ds], answers=preds))
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "name",
                "macro_f1",
                *VERTICALS,
                "delta",
                "low",
                "high",
                "fixed",
                "broken",
                "false",
                "missing",
                "wrong",
                "positive_folds",
            ]
        )
        for name, m in sorted(results.items(), key=lambda z: -z[1]["macro_f1"]):
            writer.writerow(
                [
                    name,
                    m["macro_f1"],
                    *[m["by_vertical"][k]["f1"] for k in VERTICALS],
                    m["delta"],
                    *m["ci"],
                    m["fixed"],
                    m["broken"],
                    m["false"],
                    m["missing"],
                    m["wrong"],
                    sum(d > 0 for d in m["folds"]),
                ]
            )


def run(pair, stage, val, output):
    output.mkdir(exist_ok=True, parents=True)
    ds = load_dialogues(val, True)
    pool, splits, mask, ref, base, blocks, signals = design(pair, stage, ds)
    y = np.zeros_like(mask)
    for i, r in enumerate(pool):
        if r["target"] in r["opts"]:
            y[i, r["opts"].index(r["target"])] = True
    scores = {}
    preds = {}

    def record(name, s):
        scores[name] = s
        preds[name] = [r["opts"][j] for r, j in zip(pool, s.argmax(1))]
        print(name, exact_macro_f1(ds, preds[name])["macro_f1"], flush=True)

    with threadpool_limits(limits=1):
        for tag, names in BLOCKS.items():
            x = np.column_stack([base] + [blocks[k] for k in names])
            record(tag, crossfit(x, mask, y, splits))
            if tag == "Pair" and preds[tag] != ref:
                raise ValueError("Pair replay mismatch")
            if tag in ("Pair", "Core", "Full", "FullFew"):
                record(tag + "_joint", crossfit(x, mask, y, splits, True))
                record(tag + "_blend", (scores[tag] + scores[tag + "_joint"]) / 2)
        extended = np.column_stack([base] + [blocks[k] for k in BLOCKS["Full"]])
        repeated = stability(ds, pool, splits, base, extended, mask, y, signals)
    selected = review(ref, signals)
    save(
        output / "review.json",
        dict(
            ids=[d.chat_id for d, i in zip(ds, selected) if i],
            repeated=repeated,
            errors=sum(int(i and a != d.target) for d, i, a in zip(ds, selected, ref)),
        ),
    )
    for tag in ("Full", "Core", "List"):
        record("Review_" + tag, np.where(selected[:, None], scores[tag], scores["Pair"]))
    analyze(ds, pool, splits, ref, preds, output)
    save(
        output / "protocol.json",
        dict(
            inputs=[digest(f) for f in (pair, stage, val)],
            models=BLOCKS,
            folds=[h for _, h in splits],
            seed=42,
            bootstrap=5000,
        ),
    )
    np.savez_compressed(output / "scores.npz", **scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair", "stage", "val", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(**vars(parser.parse_args()))

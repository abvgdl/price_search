"""Frozen ranking, train-only calibration and exact span evaluation."""

from collections import defaultdict

import numpy as np

from .data import NONE, VERTICALS, load_dialogues
from .metrics import exact_macro_f1
from .pair_eval import bootstrap
from .pair_io import group, read, save


def setup(folder):
    inp = folder / "inputs"
    tr, va = [load_dialogues(inp / name, True) for name in ["train.csv", "val.csv"]]
    rows = read(inp / "ranked.json")
    ds = tr + va
    assert [r["id"] for r in rows] == [d.chat_id for d in ds]
    folds = defaultdict(set)
    keys = [group(d) for d in ds]
    for k, r in zip(keys, rows):
        folds[k].add(r["fold"])
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        if r["fold"] == -1:
            idx["val"].append(i)
        elif len(folds[keys[i]]) > 1:
            idx["excluded"].append(i)
        elif r["fold"] == 0:
            idx["cal"].append(i)
        elif r["options"]:
            idx["dev" if int(keys[i][:8], 16) % 10 == 0 else "fit"].append(i)
    for part in ("cal", "fit", "dev", "val", "excluded"):
        print(part, len(idx[part]))
    save(folder / "split.json", dict(idx))
    return ds, rows, idx


def mixers():
    for k in (1, 3, 5, 8):
        for kind in (
            ["validator"] if k == 1 else ["validator", "product", "mean", "blend25", "blend75"]
        ):
            yield dict(k=k, kind=kind)


def best(row, values, rule):
    k, kind = rule["k"], rule["kind"]
    if not row["options"]:
        return NONE, -1.0
    scores = []
    for o, v in zip(row["options"][:k], values[:k], strict=True):
        e = o["e"]
        scores.append(
            {
                "validator": v,
                "product": v * e,
                "mean": (e + v) / 2,
                "blend25": 0.25 * e + 0.75 * v,
                "blend75": 0.75 * e + 0.25 * v,
            }[kind]
        )
    j = max(range(len(scores)), key=scores.__getitem__)
    return row["options"][j]["text"], scores[j]


def tune(ds, idx, ranked):
    # Fast grid, exact F1. A wrong price adds a prediction without adding a match.
    cuts = np.arange(201) / 200
    quality = np.zeros(len(cuts))
    for v in VERTICALS:
        ids = [i for i in idx if ds[i].vertical == v]
        scores = np.array([ranked[i][1] for i in ids])
        correct = np.array([ds[i].target == ranked[i][0] != NONE for i in ids], bool)
        n = sum(ds[i].target != NONE for i in ids)
        use = scores[:, None] >= cuts
        quality += 0.5 * (use & correct[:, None]).sum(0) / np.maximum(1, n + use.sum(0))
    j = max(range(len(cuts)), key=lambda i: (quality[i], -abs(cuts[i] - 0.36)))
    return float(cuts[j]), float(quality[j])


def apply(ranked, ids, t):
    return [ranked[i][0] if ranked[i][1] >= t else NONE for i in ids]


def evaluate(folder, ds, rows, idx, name, ranked, rule, threshold=None):
    cal, va = idx["cal"], idx["val"]
    if threshold is None:
        threshold, score = tune(ds, cal, ranked)
    else:
        score = exact_macro_f1([ds[i] for i in cal], apply(ranked, cal, threshold))["macro_f1"]
    pred = apply(ranked, va, threshold)
    val = [ds[i] for i in va]
    stats = exact_macro_f1(val, pred)
    baseline = read(folder / "inputs" / "baseline.json")
    ref = baseline["answers"]
    assert baseline["ids"] == [d.chat_id for d in val]
    if name == "B":
        assert pred == ref and abs(stats["macro_f1"] - 0.835546978512977) < 1e-8
    stats.update(
        rule=rule,
        threshold=threshold,
        cal_macro=score,
        delta=stats["macro_f1"] - 0.835546978512977,
        ci=bootstrap(val, ref, pred, dict(bootstrap=5000), 42),
    )
    for v in (*VERTICALS, "all"):
        ix = [j for j, d in enumerate(val) if v in ("all", d.vertical)]
        stats[v] = dict(
            fixed=sum(ref[j] != val[j].target == pred[j] for j in ix),
            broken=sum(ref[j] == val[j].target != pred[j] for j in ix),
            false_prices=sum(val[j].target == NONE != pred[j] for j in ix),
            lost=sum(ref[j] == val[j].target != NONE and pred[j] == NONE for j in ix),
            missed=sum(val[j].target != NONE == pred[j] for j in ix),
            wrong=sum(
                val[j].target != NONE and pred[j] != NONE and pred[j] != val[j].target for j in ix
            ),
            top_correct=sum(val[j].target == ranked[va[j]][0] != NONE for j in ix),
        )
    save(
        folder / (name + "_predictions.json"),
        dict(
            ids=baseline["ids"],
            predictions=pred,
            top_scores=[ranked[i] for i in va],
            cal_top_scores=[ranked[i] for i in cal],
        ),
    )
    save(folder / (name + "_metrics.json"), stats)
    print(name, round(score, 5), threshold, round(stats["macro_f1"], 5), stats["ci"])
    return stats


def compare_k(folder, ds, rows, idx, name, values):
    ids = idx["cal"] + idx["val"]
    winners = {}
    table = []
    for r in mixers():
        ranks = {i: best(rows[i], values[i], r) for i in ids}
        t, q = tune(ds, idx["cal"], ranks)
        table.append(dict(**r, threshold=t, cal_macro=q))
        k = r["k"]
        if k not in winners or q > winners[k][0]:
            winners[k] = (q, r, ranks)
    save(folder / (name + "_grid.json"), table)
    for k, (q, r, ranks) in winners.items():
        if name == "frozen" and k == 1:
            evaluate(folder, ds, rows, idx, "B", ranks, dict(model="frozen", **r), 0.36)
        evaluate(folder, ds, rows, idx, f"{name}_{k}", ranks, dict(model=name, **r))


def frozen(folder, ds, rows, idx):
    values = {i: [o["b"] for o in rows[i]["options"]] for i in idx["cal"] + idx["val"]}
    compare_k(folder, ds, rows, idx, "frozen", values)
    # Hold the top-3 scoring rule and threshold fixed to isolate the effect of additional candidates.
    matched = read(folder / "frozen_3_metrics.json")
    rule = {**matched["rule"], "k": 1}
    ranks = {i: best(rows[i], values[i], rule) for i in values}
    evaluate(folder, ds, rows, idx, "frozen_1_blend", ranks, rule, matched["threshold"])

"""Fit policies only on internal train partitions. Each policy returns a text or NONE."""

import csv
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import NONE, VERTICALS
from .metrics import exact_macro_f1, ratio
from .pair_eval import bootstrap
from .pair_io import save


def matrix(values, n):
    a = np.zeros((n, 8))
    if len(values) != n:
        raise ValueError("Score count mismatch")
    for i, seq in enumerate(values):
        a[i, : len(seq)] = seq
    if not np.isfinite(a).all():
        raise ValueError("Invalid scores")
    return a


def arrays(rows, scores):
    n = len(rows)
    mask = np.arange(8)[None, :] < np.array([len(row) for row in rows])[:, None]
    x = {}
    for name, values in scores.items():
        if name.startswith("P"):
            x[name] = np.asarray(values).reshape(n)
        elif name.startswith("L"):
            x[name] = matrix([[p / (p + s[0] + 1e-20) for p in s[1:]] for s in values], n)
        else:
            x[name] = matrix(values, n)
    for k in x:
        if not k.startswith("P"):
            x[k][~mask] = 0.0
    return mask, x


def labels(ds, rows):
    return matrix(
        [
            [float(d.target == r["text"] and d.target != NONE) for r in g]
            for d, g in zip(ds, rows, strict=True)
        ],
        len(ds),
    )


def ranking(ds, rows, mask, scores):
    hits = labels(ds, rows)
    pos = np.array([d.target != NONE for d in ds])
    ranks = np.argsort(-np.where(mask, scores, -1.0), kind="stable")
    found = np.take_along_axis(hits, ranks, axis=1)
    result = {}
    for v in ("all", *VERTICALS):
        ids = np.array([v in ("all", d.vertical) for d in ds])
        y = found[ids]
        n, covered = int(pos[ids].sum()), int(y.sum())
        multi = y[mask[ids].sum(1) > 1]
        result[v] = dict(
            prices=n,
            covered=covered,
            coverage=ratio(covered, n),
            top1=int(y[:, 0].sum()),
            conditional=ratio(float(y[:, 0].sum()), covered),
            competitive=ratio(float(multi[:, 0].sum()), float(multi.sum())),
            mrr=ratio(float((y / np.arange(1, 9)).sum()), n),
            recall={k: ratio(float(y[:, :k].sum()), n) for k in (1, 3, 5, 8)},
        )
    return result


def tune(ds, correct, valid, confidence, ids):
    # Evaluate all distinct cut points once, without splitting ties.
    ids = np.asarray(ids)
    order = ids[np.argsort(-confidence[ids], kind="stable")]
    order = order[valid[order]]
    if not len(order):
        return 2.0, 0.0
    cuts = confidence[order]
    quality = np.zeros(len(order))
    for v in VERTICALS:
        in_v = np.array([d.vertical == v for d in ds])
        actual = sum(ds[i].target != NONE and in_v[i] for i in ids)
        good = np.cumsum(correct[order] & in_v[order])
        quality += 0.5 * good / np.maximum(actual + np.cumsum(in_v[order]), 1)
    quality[:-1][cuts[:-1] == cuts[1:]] = -1
    j = int(quality.argmax())
    return float(cuts[j]), float(quality[j])


def choose(mask, values):
    top = np.argmax(np.where(mask, values, -1.0), axis=1)
    return top, values[np.arange(len(top)), top]


def answers(rows, mask, values, cut):
    top, p = choose(mask, values)
    return [
        g[j]["text"] if g and prob >= cut else NONE for g, j, prob in zip(rows, top, p, strict=True)
    ]


def combine(x, names, kind):
    if kind == "mean":
        return np.mean([x[k] for k in names], axis=0)
    if kind == "product":
        return np.prod([x[k] for k in names], axis=0)
    if kind == "first":
        r, v = (x[k] for k in names)
        return np.where(np.arange(8)[None, :] == r.argmax(1)[:, None], v + 1e-12, 0.0)
    raise ValueError(kind)


def features(ds, rows, mask, x, names):
    fields = []

    def add(a):
        fields.append(np.broadcast_to(a, mask.shape)[mask])

    add(mask.sum(1)[:, None])
    for v in VERTICALS:
        add(np.array([d.vertical == v for d in ds])[:, None])
    for source in ("regex", "qa"):
        add(matrix([[int(c[source]) for c in g] for g in rows], len(rows)))
    for k in names:
        a = x[k]
        if a.ndim == 1:
            add(a[:, None])
        else:
            add(a)
            add(a.max(1)[:, None] - a)
            add((-a).argsort(1).argsort(1))
            s = np.sort(a, axis=1)
            add((s[:, -1] - s[:, -2])[:, None])
    return np.column_stack(fields)


def stack(folder, ds, rows, mask, x, rule, meta=None):
    f = features(ds, rows, mask, x, rule["names"])
    path = folder / (rule["kind"] + ".joblib")
    if meta is not None:
        train = np.isin(np.where(mask)[0], meta)
        y = labels(ds, rows)[mask]
        if rule["kind"] == "logreg":
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
        else:
            from catboost import CatBoostClassifier

            model = CatBoostClassifier(
                depth=5,
                iterations=250,
                learning_rate=0.05,
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            )
        model.fit(f[train], y[train])
        joblib.dump(model, path)
    else:
        model = joblib.load(path)
    values = np.zeros(mask.shape)
    if len(f):
        values[mask] = model.predict_proba(f)[:, 1]
    return values


def apply_rule(folder, ds, rows, scores, rule):
    mask, x = arrays(rows, scores)
    if rule["kind"] in ("logreg", "catboost"):
        values = stack(folder, ds, rows, mask, x, rule)
    else:
        values = combine(x, rule["names"], rule["kind"])
    if rule["presence"]:
        values = values * x[rule["presence"]][:, None]
    return answers(rows, mask, values, rule["cut"])


def evaluate(folder, ds, rows, scores, meta, cal, val, deadline):
    mask, x = arrays(rows, scores)
    y = labels(ds, rows)
    val_ds = [ds[i] for i in val]
    val_rows = [rows[i] for i in val]
    rules, metrics, pred, diagnostics = {}, {}, {}, {}
    enc = [k for k in x if x[k].ndim == 2]
    presence = [k for k in x if x[k].ndim == 1]
    qas = [k for k in enc if k.startswith("Q")]
    ranked = [k for k in enc if k.startswith("R")]

    def record(name, kind, names, values, pr=None):
        top, p = choose(mask, values)
        correct = y[np.arange(len(ds)), top].astype(bool)
        if pr:
            p = p * x[pr]
        cut, quality = tune(ds, correct, mask.any(1), p, cal)
        tag = name + ("+" + pr if pr else "")
        preds = [rows[i][top[i]]["text"] if rows[i] and p[i] >= cut else NONE for i in val]
        rules[tag] = dict(kind=kind, names=names, presence=pr, cut=cut)
        pred[tag] = preds
        metrics[tag] = dict(
            exact_macro_f1(val_ds, preds),
            cal=quality,
            threshold=cut,
            false_prices=sum(d.target == NONE != a for d, a in zip(val_ds, preds)),
            false_none=sum(d.target != NONE == a for d, a in zip(val_ds, preds)),
            wrong=sum(
                d.target != NONE and a not in (NONE, d.target) for d, a in zip(val_ds, preds)
            ),
        )

    def compare(name, kind, names, values=None):
        if values is None:
            values = combine(x, names, kind)
        for pr in [None, *presence]:
            record(name, kind, names, values, pr)

    for k in enc:
        compare(k, "mean", [k])
        diagnostics[k] = ranking(val_ds, val_rows, mask[val], x[k][val])
    for k in presence:
        t = [d.target != NONE for d in val_ds]
        p = x[k][val]
        seen = np.array([d.target != NONE for d in ds])
        # Tune binary F1 independently of the final extraction threshold.
        thresholds = np.linspace(0.01, 0.99, 99)
        decisions = x[k][cal, None] >= thresholds
        f1 = (
            2
            * (decisions & seen[cal, None]).sum(0)
            / np.maximum(1, decisions.sum(0) + seen[cal].sum())
        )
        cut = float(thresholds[f1.argmax()])
        tp = int(((p >= cut) & np.asarray(t)).sum())
        count = int((p >= cut).sum())
        diagnostics[k] = dict(
            roc_auc=roc_auc_score(t, p),
            pr_auc=average_precision_score(t, p),
            brier=brier_score_loss(t, p),
            cut=cut,
            precision=ratio(tp, count),
            recall=ratio(tp, sum(t)),
            f1=ratio(2 * tp, sum(t) + count),
        )
    if len(qas) > 1:
        compare("QA_mean", "mean", qas)
    for r in ranked:
        for v in [k for k in enc if k.startswith("V")]:
            for kind in ("first", "product"):
                compare(r + "_" + kind + "_" + v, kind, [r, v])

    def best(names):
        return max(names, key=lambda n: metrics[n]["cal"])

    qa = best(qas + (["QA_mean"] if len(qas) > 1 else []))
    if ranked:
        r = best(ranked)
        compare("QA_rank", "mean", [*rules[qa]["names"], r])
    for list_model in [n for n in enc if n.startswith("L")]:
        compare("QA_" + list_model, "mean", [*rules[qa]["names"], list_model])
    if len(meta) >= 100 and y[meta].sum() >= 20:
        for kind in ("logreg", "catboost"):
            if time.time() + 30 > deadline:
                break
            try:
                values = stack(folder, ds, rows, mask, x, dict(kind=kind, names=enc), meta)
            except ImportError:
                if kind != "catboost":
                    raise
                print("CatBoost отсутствует, пропуск дополнительного ансамбля")
                continue
            compare(kind, kind, enc, values)
    policy = dict(
        primary=best(list(metrics)),
        qa=qa,
        leader=max(metrics, key=lambda n: metrics[n]["macro_f1"]),
    )
    # The validation leader is reported separately and never used as primary.
    for name, m in metrics.items():
        m["ci_vs_qa"] = bootstrap(val_ds, pred[qa], pred[name], dict(bootstrap=5000), 42)
    save(folder / "diagnostics.json", diagnostics)
    save(folder / "metrics.json", metrics)
    save(folder / "predictions.json", dict(ids=[d.chat_id for d in val_ds], answers=pred))
    save(folder / "rules.json", rules)
    with (folder / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "name",
                "cal_macro",
                "macro_f1",
                *VERTICALS,
                "cut",
                "false_prices",
                "false_none",
                "wrong",
                "low_vs_qa",
                "high_vs_qa",
            ]
        )
        for k, m in sorted(metrics.items(), key=lambda z: -z[1]["cal"]):
            writer.writerow(
                [
                    k,
                    m["cal"],
                    m["macro_f1"],
                    *[m["by_vertical"][v]["f1"] for v in VERTICALS],
                    m["threshold"],
                    m["false_prices"],
                    m["false_none"],
                    m["wrong"],
                    *m["ci_vs_qa"],
                ]
            )
    save(folder / "selection.json", policy)
    print("Выбор", policy, flush=True)
    for name in set(policy.values()):
        print(name, metrics[name]["macro_f1"], flush=True)

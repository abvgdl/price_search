from itertools import combinations

import numpy as np

from .data import NONE, VERTICALS
from .metrics import exact_macro_f1
from .pair_io import save


def policies(pool, cfg):
    data = {}
    for r in pool:

        def add(name, seq, emit=True):
            data.setdefault(name, []).append(seq[0] if emit and seq else NONE)

        add("R0", r["rawcat"])
        add("R1", r["regex"])
        add("R2", r["regex"], r["emit"])
        add("R3", [x["text"] for x in r["pool"]])
        add("R4", r["cat"])
        add("R3_gate", [x["text"] for x in r["pool"]], r["gate"] >= cfg["threshold"])
        add("R4_gate", r["cat"], r["gate"] >= cfg["threshold"])
        if r["cloud"] is not None:
            add("cloud_reference", r["regex"], r["cloud"])
    return data


def search(ds, pool):
    def metrics(pairs):
        first = [
            g.index(d.target) + 1 if d.target in g else 0 for d, g in pairs if d.target != NONE
        ]
        n, hit = len(first), sum(bool(x) for x in first)
        return dict(
            n=n,
            covered=hit,
            misses=n - hit,
            coverage=hit / max(n, 1),
            mean_size=sum(len(g) for d, g in pairs) / max(len(pairs), 1),
            mrr=sum(1 / x for x in first if x) / max(n, 1),
            top1_given_coverage=first.count(1) / max(1, hit),
            recall={k: sum(0 < x <= k for x in first) / max(1, n) for k in (1, 3, 5, 8)},
        )

    orders = dict(
        G0=[r["regex"] for r in pool],
        G1=[r["qa"] for r in pool],
        G2=[[c["text"] for c in r["pool"]] for r in pool],
        G3=[r["opts"][1:] for r in pool],
        R0=[r["rawcat"] for r in pool],
        R4=[r["cat"] for r in pool],
    )
    result = {
        k: {
            v: metrics([(d, g) for d, g in zip(ds, seqs) if v in ("all", d.vertical)])
            for v in ["all", *VERTICALS]
        }
        for k, seqs in orders.items()
    }
    new = [
        i
        for i, d in enumerate(ds)
        if d.target in orders["G2"][i] and d.target not in orders["G0"][i]
    ]
    result["new"] = dict(
        found=len(new),
        kept=sum(ds[i].target in orders["G3"][i] for i in new),
        first=sum(ds[i].target in orders["G2"][i][:1] for i in new),
    )
    for name, seqs in orders.items():
        result[name]["changes_vs_e5"] = dict(
            fixed=sum(
                d.target != NONE and d.target not in a[:1] and d.target in b[:1]
                for d, a, b in zip(ds, orders["G0"], seqs)
            ),
            broken=sum(
                d.target != NONE and d.target in a[:1] and d.target not in b[:1]
                for d, a, b in zip(ds, orders["G0"], seqs)
            ),
        )
    result["new"]["reserve_one_kept"] = sum(
        ds[i].target in list(dict.fromkeys(orders["G1"][i][:1] + orders["G2"][i]))[:8] for i in new
    )
    return result


def bootstrap(ds, a, b, opts, seed):
    rng = np.random.default_rng(seed)
    delta = np.zeros(opts["bootstrap"])
    for v in VERTICALS:
        ids = [i for i, d in enumerate(ds) if d.vertical == v]
        if not ids:
            continue

        def row(i):
            t = ds[i].target
            return [
                x
                for p in (a[i], b[i])
                for x in (int(t == p != NONE), int(t != NONE) + int(p != NONE))
            ]

        events, counts = np.unique([row(i) for i in ids], axis=0, return_counts=True)
        ca, da, cb, db = (rng.multinomial(len(ids), counts / len(ids), len(delta)) @ events).T
        delta += (cb / np.maximum(db, 1) - ca / np.maximum(da, 1)) / 2
    return np.quantile(delta, [0.025, 0.975]).tolist()


def evaluate(ds, pool, pred, folder, cfg):
    baseline = pred["R2"]
    available = [d.target in r["opts"][1:] for d, r in zip(ds, pool)]
    stats = {}
    for tag, p in pred.items():
        m = exact_macro_f1(ds, p)
        for v in VERTICALS:
            counts = [(d.target, b) for d, b in zip(ds, p) if d.vertical == v]
            m["by_vertical"][v].update(
                false=sum(a == NONE != b for a, b in counts),
                missing=sum(a != NONE == b for a, b in counts),
                wrong=sum(a != NONE and b != NONE and a != b for a, b in counts),
            )
        m.update(
            fixed=sum(a != d.target == b for d, a, b in zip(ds, baseline, p)),
            broken=sum(a == d.target != b for d, a, b in zip(ds, baseline, p)),
            correct_available=sum(ok and d.target == b for ok, d, b in zip(available, ds, p)),
            available=sum(available),
            delta=m["macro_f1"] - stats.get("R2", m)["macro_f1"],
        )
        stats[tag] = m
    for name, m in stats.items():
        m["delta"] = m["macro_f1"] - stats["R2"]["macro_f1"]
        m["ci95"] = bootstrap(ds, baseline, pred[name], cfg["ensemble"], cfg["seed"])
    candidates = [k for k in stats if k != "cloud_reference"]
    top = max(candidates, key=lambda k: stats[k]["macro_f1"])
    chosen = top if stats[top]["ci95"][0] > 0 else "R2"
    results = dict(
        metrics=stats, leader=top, selected=chosen, reason="Positive lower bound vs R2 required"
    )
    results["oracle_pool"] = exact_macro_f1(
        ds,
        [
            d.target if d.target in [c["text"] for c in r["pool"]] else NONE
            for d, r in zip(ds, pool)
        ],
    )
    results["oracle_models"] = exact_macro_f1(
        ds,
        [
            d.target
            if any(pred[k][i] == d.target for k in candidates)
            else NONE
            if any(pred[k][i] == NONE for k in candidates)
            else baseline[i]
            for i, d in enumerate(ds)
        ],
    )
    comparisons = {}
    for a, b in combinations(
        [k for k in pred if k in ("R2", "qwen_zero", "tlite_zero", "qwen_few", "tlite_few", top)], 2
    ):
        x, y = [np.array([d.target != z for d, z in zip(ds, pred[k])]) for k in (a, b)]
        comparisons[a + " vs " + b] = dict(
            both=int(sum(x & y)),
            fixed=int(sum(x & ~y)),
            broken=int(sum(~x & y)),
            disagreement=sum(i != j for i, j in zip(pred[a], pred[b])),
            correlation=float(np.corrcoef(x, y)[0, 1]) if x.std() * y.std() else None,
        )
    results["pairs"] = comparisons
    results["cascade"] = {}

    def uncertainty(r):
        e = [x["e5_score"] for x in r["pool"]] + [0.0, 0.0]
        p = np.array(e) + 1e-10
        p /= p.sum()
        return (
            1
            - abs(r["gate"] - cfg["threshold"])
            + 1
            - e[0]
            + 1
            - (e[0] - e[1])
            + int(r["cat"][:1] != r["opts"][1:2])
            + abs(r["p"] - e[0])
            - float(p @ np.log(p))
            + 0.4 * (r["v"] == "Services")
        )

    order = sorted(
        [i for i, r in enumerate(pool) if len(r["opts"]) > 1], key=lambda i: -uncertainty(pool[i])
    )
    ensembles = [k for k in candidates if ":" in k]
    if ensembles and order:
        ensemble = max(ensembles, key=lambda k: stats[k]["macro_f1"])
        for fraction in cfg["ensemble"]["cascade"]:
            ids = set(order[: round(fraction * len(order))])
            p = [pred[ensemble][i] if i in ids else b for i, b in enumerate(baseline)]
            results["cascade"][fraction] = dict(
                name=ensemble, calls=len(ids), share=len(ids) / len(ds), **exact_macro_f1(ds, p)
            )
    save(
        folder / "errors.json",
        [
            dict(
                id=d.chat_id,
                target=d.target,
                answers={
                    k: pred[k][i]
                    for k in ["R2", top, "qwen_zero", "tlite_zero", "qwen_few", "tlite_few"]
                    if k in pred
                },
            )
            for i, d in enumerate(ds)
            if d.vertical == "Services"
            or any(
                pred.get("qwen_" + s, baseline)[i] != pred.get("tlite_" + s, baseline)[i]
                for s in cfg["shots"]
            )
        ],
    )
    save(folder / "predictions.json", dict(ids=[d.chat_id for d in ds], answers=pred))
    save(folder / "metrics.json", results)
    print("Top", top, stats[top]["macro_f1"], "Selected", chosen)
    return results

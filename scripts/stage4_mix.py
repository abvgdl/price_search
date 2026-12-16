"""Combine frozen stage 4 decisions and calibrate B+C on fold 0 only."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from avito_price.candidates import generate
from avito_price.data import NONE, VERTICALS, load_dialogues
from avito_price.metrics import exact_macro_f1
from avito_price.pair_eval import bootstrap


def main(root, submit=None):
    with zipfile.ZipFile(root / "runs/stage4_received/stage4_report.zip") as z:
        p, o, b = [
            json.loads(z.read(n + ".json")) for n in ("predictions", "oof", "B_validator_done")
        ]
    with zipfile.ZipFile(root / "runs/delivery/stage4_inputs.zip") as z:
        for name in ["train.csv", "val.csv"]:
            assert z.read(name) == (root / "data" / name).read_bytes()
        gate, reference = json.loads(z.read("scores.json"))
    train, val = [load_dialogues(root / "data" / n, True) for n in ["train.csv", "val.csv"]]
    assert p["chat_id"] == [d.chat_id for d in val]
    assert o["fold"] == [r[0] for r in gate]
    groups, vg = [generate(ds, "extended") for ds in [train, val]]

    def features(d, g, top, prob, score, cat_top, cat):
        return [
            prob,
            score,
            cat,
            score / max(cat, 1e-9),
            int(top == cat_top),
            len(g),
            *[int(d.vertical == v) for v in VERTICALS],
        ]

    X = [
        features(d, groups[i], o["top"][i], o["score"][i], *gate[i][1:])
        for i, d in enumerate(train)
    ]
    ids = [i for i, k in enumerate(o["fold"]) if k and groups[i]]
    cal = [i for i, k in enumerate(o["fold"]) if k == 0]
    meta = CatBoostClassifier(
        iterations=200,
        depth=4,
        learning_rate=0.05,
        random_seed=42,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    meta.fit([X[i] for i in ids], [int(o["top"][i] == train[i].target) for i in ids])
    c = meta.predict_proba([X[i] for i in cal])[:, 1]
    cv = meta.predict_proba(
        [features(d, g, t, *r[1:]) for d, g, t, r in zip(val, vg, p["top"], reference)]
    )[:, 1]
    diff = max(abs(cv - p["scores"]["C_meta"]))
    print(
        "MAE",
        np.mean(abs(cv - p["scores"]["C_meta"])),
        "different",
        sum((cv >= 0.4) != (np.array(p["scores"]["C_meta"]) >= 0.4)),
    )
    assert b["scores"][len(cal) :] == p["scores"]["B_validator"]
    bc = np.array(b["scores"][: len(cal)])
    bv = np.array(p["scores"]["B_validator"])
    keys = ["B_validator", "C_meta", "D_vertical"]
    predictions = {k: p["predictions"][k] for k in keys}
    predictions["vote"] = [
        t if sum(p["predictions"][k][i] != NONE for k in keys) >= 2 else NONE
        for i, t in enumerate(p["top"])
    ]
    cuts = {}
    for tag, sc, sv, vertical in [
        ("B_vertical", bc, bv, True),
        ("BC", (bc + c) / 2, (bv + cv) / 2, False),
        ("BC_vertical", (bc + c) / 2, (bv + cv) / 2, True),
    ]:
        cuts[tag] = {}
        for v in VERTICALS if vertical else ["all"]:
            ix = [j for j, i in enumerate(cal) if v in ("all", train[i].vertical)]
            ds = [train[cal[j]] for j in ix]

            def metric(th):
                ans = [o["top"][cal[j]] if sc[j] >= th else NONE for j in ix]
                return exact_macro_f1(ds, ans)["macro_f1"], -abs(th - 0.105)

            cuts[tag][v] = max([i / 200 for i in range(201)], key=metric)
        predictions[tag] = [
            t if s >= cuts[tag][d.vertical if vertical else "all"] else NONE
            for t, s, d in zip(p["top"], sv, val)
        ]
    original = (bv + np.asarray(p["scores"]["C_meta"])) / 2
    predictions["BC_vertical_sensitivity"] = [
        t if s >= cuts["BC_vertical"][d.vertical] else NONE
        for d, t, s in zip(val, p["top"], original)
    ]
    predictions["BC_fixed"] = [t if s >= 0.5 else NONE for t, s in zip(p["top"], original)]
    base = predictions["B_validator"]
    results = {}
    for tag, ans in predictions.items():
        stats = exact_macro_f1(val, ans)
        stats["ci_vs_B"] = bootstrap(val, base, ans, dict(bootstrap=5000), 42)
        for v in ["all", *VERTICALS]:
            rows = [(d.target, a, x) for d, a, x in zip(val, base, ans) if v in ("all", d.vertical)]
            stats[v] = dict(
                fixed=sum(a != t == x for t, a, x in rows),
                broken=sum(a == t != x for t, a, x in rows),
                false=sum(t == NONE != x for t, a, x in rows),
                exact=sum(t == x != NONE for t, a, x in rows),
            )
        results[tag] = stats
        print(
            tag,
            round(stats["macro_f1"], 6),
            [round(x["f1"], 5) for x in stats["by_vertical"].values()],
            stats["all"],
            stats["Services"],
            stats["ci_vs_B"],
        )
    print("cal", len(cal), "max diff", diff, cuts)
    if submit is not None:
        return submit(root, meta, features, cuts["BC_vertical"], results)
    out = root / "runs/stage4_received/stage4_mix.json"
    out.write_text(
        json.dumps(
            dict(
                metrics=results,
                thresholds=cuts,
                calibration_size=len(cal),
                max_diff=diff,
                ids=p["chat_id"],
                predictions=predictions,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))

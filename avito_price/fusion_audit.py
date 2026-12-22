"""Matched linear control, seed stability and paired comparisons for Neural Fusion."""

import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import NONE, VERTICALS
from .metrics import exact_macro_f1
from .neural_fusion import SEEDS, VARIANTS, representation
from .pair_dt_gate import load_inputs
from .pair_eval import bootstrap
from .pair_fusion import crossfit
from .pair_io import read, save
from .pair_mix import sources


def audit(data, report, out):
    ds, pool, _, parts, ref, mask, t, v, y, d = load_inputs(data, report)
    rows = []
    truth = np.array([a.target != NONE for a in ds])

    def decode(ids):
        return [r["opts"][i] for r, i in zip(pool, ids)]

    def macro(ans):
        return exact_macro_f1(ds, ans)["macro_f1"]

    all_preds = {}
    for side in ("Pair", "NoLLM"):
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
        x, _ = representation(pool, ps, raw, mask, truth, d, t, y, None)
        linear = crossfit(x[mask].astype(float), mask, y, parts)
        with np.load(out / (side + "_base.npz")) as f:
            scores = {"base": f["p"], "linear": linear}
        meta = {}
        for tag in VARIANTS:
            epochs = []
            pp = []
            for seed in SEEDS:
                s = np.zeros_like(linear)
                for k, (_, held) in enumerate(parts):
                    with np.load(out / f"{side}_{tag}_{k}_{seed}.npz") as z:
                        assert all(np.isfinite(z[key]).all() for key in z.files)
                        assert np.array_equal(z["idx"], held)
                        s[held] = z["p"]
                        epochs.append(float(z["best"]))
                assert np.allclose(s.sum(1), 1) and not s[~mask].any()
                pp.append(s)
            scores[tag] = np.mean(pp, 0)
            meta[tag] = [float(np.median(epochs)), *[macro(decode(s.argmax(1))) for s in pp]]
        preds = {k: decode(p.argmax(1)) for k, p in scores.items()}
        assert all(preds[k] == val for k, val in read(out / (side + ".json")).items())
        all_preds[side] = preds
        save(out / (side + "_linear.json"), preds["linear"])
        base = preds["base"]
        for tag, p in scores.items():
            ans = preds[tag]
            top = decode(np.where(mask[:, 1], 1 + p[:, 1:].argmax(1), 0))
            m = exact_macro_f1(ds, ans)
            row = dict(
                side=side,
                model=tag,
                macro=m["macro_f1"],
                **{vert: m["by_vertical"][vert]["f1"] for vert in VERTICALS},
            )
            for key, b in [
                ("base", base),
                ("linear", preds["linear"]),
                ("pair", all_preds["Pair"]["base"]),
            ]:
                row[key + "_delta"] = macro(ans) - macro(b)
                row[key + "_low"], row[key + "_high"] = bootstrap(
                    ds, b, ans, dict(bootstrap=10000), 42
                )
            row["fold_wins"] = sum(
                macro_subset(ds, ans, h) > macro_subset(ds, base, h) for _, h in parts
            )
            row["fixed"] = sum(a != r.target == b for a, b, r in zip(base, ans, ds))
            row["broken"] = sum(a == r.target != b for a, b, r in zip(base, ans, ds))
            for pre, ix in [("", range(len(ds))), ("S_", np.flatnonzero(v == "Services"))]:
                row[pre + "top"] = sum(top[i] == ds[i].target != NONE for i in ix)
                row[pre + "false"] = sum(ans[i] != NONE == ds[i].target for i in ix)
                row[pre + "miss"] = sum(ans[i] == NONE != ds[i].target for i in ix)
                row[pre + "wrong"] = sum(
                    ans[i] != NONE and ds[i].target not in (NONE, ans[i]) for i in ix
                )
            row.update(zip(["median_epoch"] + list(map(str, SEEDS)), meta.get(tag, [""] * 4)))
            rows.append(row)
    with (out / "comparison.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    direct = {}
    for side, p in all_preds.items():
        for a, b in [
            ("attn", "sets"),
            ("attn_cal", "sets_cal"),
            ("attn_cal", "attn"),
            ("sets_cal", "sets"),
        ]:
            direct[side + " " + a + " vs " + b] = [
                macro(p[a]) - macro(p[b]),
                *bootstrap(ds, p[b], p[a], dict(bootstrap=10000), 42),
            ]
    save(out / "contrasts.json", direct)


def macro_subset(ds, p, idx):
    return exact_macro_f1([ds[i] for i in idx], [p[i] for i in idx])["macro_f1"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("data", "report", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    with threadpool_limits(limits=1):
        audit(**vars(parser.parse_args()))

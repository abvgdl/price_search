"""Evaluate encoder-only alternatives on Pair's frozen validation folds."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from .data import NONE, VERTICALS, load_dialogues
from .metrics import exact_macro_f1
from .pair_ablation import add_validator, splits_for, stack
from .pair_eval import bootstrap
from .pair_io import group, key, read, save
from .pair_mix import sources
from .stage4_store import digest


def calibrate(ds, qa, folds):
    best = [max(q, key=lambda x: x["score"], default=dict(text=NONE, score=-np.inf)) for q in qa]
    scores = np.array([r["score"] for r in best])
    text = np.array([r["text"] for r in best])
    target = np.array([d.target for d in ds])
    vertical = np.array([d.vertical for d in ds])
    grid = np.arange(-8, 8.01, 0.25)
    valid = scores[:, None] > grid
    hit = valid & ((text == target) & (target != NONE))[:, None]
    answers, thresholds = [NONE] * len(ds), []
    for fit, test in folds:
        quality = np.zeros(len(grid))
        for v in VERTICALS:
            ix = np.array(fit)[vertical[fit] == v]
            denom = (target[ix] != NONE).sum() + valid[ix].sum(axis=0)
            quality += 2 * hit[ix].sum(axis=0) / np.maximum(denom, 1)
        j = max(range(len(grid)), key=lambda i: (quality[i], -abs(grid[i])))
        thresholds.append(float(grid[j]))
        for i in test:
            answers[i] = str(text[i]) if valid[i, j] else NONE
    return answers, thresholds


def run(report, val, previous, output):
    ds = load_dialogues(val, True)
    with ZipFile(report) as z:

        def get(name):
            return json.loads(z.read("val/full/" + name + ".json"))

        pool, qa = get("pool"), get("qa")
        folds = list(splits_for(pool, get("folds")))
    assert len(ds) == len(pool) == len(qa)
    for d, r in zip(ds, pool):
        assert (d.chat_id, d.target, group(d)) == (r["id"], r["target"], r["group"])
    cache = read(previous / "validator.json")
    assert cache["signature"] == key([digest(report), digest(val)])
    cfg = dict(
        qa=dict(enabled=True),
        variant="full",
        presence=True,
        e5=True,
        cat=True,
        qwen=dict(enabled=False),
        tlite=dict(enabled=False),
    )
    ps, raw = sources(None, pool, cfg)
    mask = np.arange(9)[None, :] < np.array([len(r["opts"]) for r in pool])[:, None]
    add_validator(ps, raw, cache["values"], mask)
    pred = {}
    pred["QA_direct"] = [
        max(q, key=lambda x: x["score"])["text"] if q and max(x["score"] for x in q) > 0 else NONE
        for q in qa
    ]
    pred["QA_calibrated"], cuts = calibrate(ds, qa, folds)
    with threadpool_limits(limits=1):
        for spec in [
            "qa+validator",
            "qa+presence",
            "qa+cat+presence",
            "qa+cat+presence+validator",
            "e5+qa+presence",
            "e5+cat+qa+presence",
            "e5+cat+qa+presence+validator",
        ]:
            pred[spec] = stack(pool, ps, raw, spec.split("+"), mask, folds, 0.5)
    # Archived decoder predictions are used only for the paired comparison.
    old = read(previous / "predictions.json")
    assert old["ids"] == [d.chat_id for d in ds]
    for name, tag in [
        ("QA_direct", "QA_direct"),
        ("qa+cat+presence", "no_llm"),
        ("qa+cat+presence+validator", "no_llm_B"),
    ]:
        assert pred[name] == old["answers"][tag]
    ref = old["answers"]["A5"]
    reference = exact_macro_f1(ds, ref)["macro_f1"]
    output.mkdir(parents=True, exist_ok=True)
    save(output / "predictions.json", dict(ids=old["ids"], answers=pred, thresholds=cuts))
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["model", "macro_f1", *VERTICALS, "delta_vs_A5", "low", "high", "fixed", "broken"]
        )
        for name, answers in pred.items():
            m = exact_macro_f1(ds, answers)
            row = [
                name,
                m["macro_f1"],
                *[m["by_vertical"][v]["f1"] for v in VERTICALS],
                m["macro_f1"] - reference,
                *bootstrap(ds, ref, answers, dict(bootstrap=5000), 42),
                sum(a != d.target == b for d, a, b in zip(ds, ref, answers)),
                sum(a == d.target != b for d, a, b in zip(ds, ref, answers)),
            ]
            writer.writerow(row)
            print(name, *(round(x, 5) for x in row[1:]))
    print("QA thresholds", cuts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["report", "val", "previous", "output"]:
        parser.add_argument("--" + name, required=True, type=Path)
    run(**vars(parser.parse_args()))

"""Replay Pair stacking on frozen val options and out-of-fold splits."""

import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from .data import NONE, VERTICALS, load_dialogues
from .metrics import exact_macro_f1
from .pair_eval import bootstrap
from .pair_io import batches, group, key, read, save
from .stage4_store import digest


def validator(inputs, out, ds, pool, signature):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    from .encoder_ranker import encode_dialogue_candidates, load_tokenizer

    start = time.monotonic()
    weights = inputs / "B_validator.pt"
    version = digest(weights)
    assert version == read(inputs / "manifest.json")["B_validator.pt"]
    tok = load_tokenizer(inputs / "tokenizer", None)
    net = AutoModelForSequenceClassification.from_config(
        AutoConfig.from_pretrained(inputs / "architecture")
    )
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()
    tasks = []
    for d, r in zip(ds, pool, strict=True):
        mapping = {c["text"]: c for c in r["pool"]}
        candidates = []
        for t in r["opts"][1:]:
            m = min(
                mapping[t]["mentions"], key=lambda x: (x["message_index"], x["start"], x["end"])
            )
            assert m["text"] == t
            candidates.append(SimpleNamespace(**m))
        for s in encode_dialogue_candidates(d, candidates, tok, 256):
            tasks.append((s, len(s), s))

    @torch.inference_mode()
    def forward(rows):
        batch = tok.pad({"input_ids": rows}, return_tensors="pt")
        return net(**batch).logits.softmax(-1)[:, 1].tolist()

    print("Scoring", len(tasks), "candidates on CPU", flush=True)
    scores = iter(batches(out / "validator.db", version, tasks, 32, forward))
    values = [[next(scores) for _ in r["opts"][1:]] for r in pool]
    save(
        out / "validator.json",
        dict(signature=signature, weights=version, values=values, seconds=time.monotonic() - start),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["report", "inputs", "output"]:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--phase", choices=["validator", "compare", "all"], default="all")
    args = parser.parse_args()
    out, inputs = args.output, args.inputs
    out.mkdir(exist_ok=True, parents=True)
    manifest = read(inputs / "manifest.json")
    files = ["val.csv", "architecture/config.json", "B_validator.pt"]
    files.extend(k for k in manifest if k.startswith("tokenizer/"))
    for name in files:
        assert digest(inputs / name) == manifest[name], name
    ds = load_dialogues(inputs / "val.csv", True)
    with ZipFile(args.report) as z:

        def get(name):
            return json.loads(z.read("val/full/" + name + ".json"))

        pool = get("pool")
        assert len(ds) == len(pool)
        for d, r in zip(ds, pool):
            assert (d.chat_id, d.vertical, d.target, group(d)) == (
                r["id"],
                r["v"],
                r["target"],
                r["group"],
            )
            assert r["opts"][0] == NONE and len(r["opts"]) <= 9
        signature = key([digest(args.report), digest(inputs / "val.csv")])
        if args.phase in ("validator", "all"):
            validator(inputs, out, ds, pool, signature)
        if args.phase in ("compare", "all"):
            compare(inputs, out, ds, pool, signature, get)


Q, T = "qwen_zero", "tlite_zero"
BASE = (Q, T, "cat", "qa", "presence")
SPECS = {
    "A0": ("qa",),
    "A1": ("cat_neutral", "qa"),
    "A2": (Q, "qa"),
    "A3": (T, "qa"),
    "A4": (Q, T, "qa"),
    "A5": BASE,
    "A6": (*BASE, "validator"),
    "A7": (Q, T, "e5", "cat", "qa", "presence", "validator"),
    "QA_stack": ("qa",),
    "no_qa_features": (Q, T, "cat", "presence"),
    "no_qwen": BASE[1:],
    "no_tlite": (Q, "cat", "qa", "presence"),
    "no_cat": (Q, T, "qa", "presence"),
    "no_presence": (Q, T, "cat_neutral", "qa"),
    "plus_e5": (Q, T, "e5", "cat", "qa", "presence"),
    "no_llm": ("cat", "qa", "presence"),
    "no_llm_B": ("cat", "qa", "presence", "validator"),
}


def splits_for(pool, folds):
    parts = folds["outer"]
    assert len(parts) == 5 and sorted(sum(parts, [])) == list(range(len(pool)))
    assert all(0 <= i < len(pool) for i in folds["excluded"])
    for test in parts:
        fit = sorted(set(range(len(pool))) - set(test) - set(folds["excluded"]))
        assert not {pool[i]["group"] for i in fit}.intersection(pool[i]["group"] for i in test)
        yield fit, test


def add_validator(ps, raw, values, mask):
    # Independent candidate probabilities. A missing bid is plausible if even the best is weak.
    x = np.zeros(mask.shape)
    for i, vals in enumerate(values):
        assert len(vals) == mask[i].sum() - 1
        x[i, 1 : len(vals) + 1] = vals
        x[i, 0] = 1 - max(vals, default=0.0)
    assert len(values) == len(mask)
    assert np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()
    raw["validator"] = x
    ps["validator"] = x / x.sum(1, keepdims=True)


def stack(pool, ps, raw, names, mask, splits, c):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .pair_mix import features, stack_predict

    x = features(pool, ps, raw, names, mask)
    ids, cols = np.where(mask)
    y = np.array([r["opts"].index(r["target"]) if r["target"] in r["opts"] else -1 for r in pool])
    labels = (cols == y[ids]).astype(int)
    scores = np.zeros(mask.shape)
    for fit, test in splits:
        fit_rows = np.isin(ids, fit)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=800))
        model.fit(x[fit_rows], labels[fit_rows])
        scores[test] = stack_predict(model, x, mask)[test]
    return [r["opts"][j] for r, j in zip(pool, scores.argmax(1))]


def compare(inputs, out, ds, pool, signature, get):
    from tempfile import TemporaryDirectory

    from threadpoolctl import threadpool_limits

    from .pair_mix import sources

    start = time.monotonic()
    cfg = get("config")["config"]
    assert cfg["variant"] == "full" and cfg["k"] == 8 and cfg["presence"]
    cfg["shots"] = ["zero"]
    folds = get("folds")
    splits = list(splits_for(pool, folds))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for tag in (Q, T):
            save(folder / (tag + ".json"), get(tag))
        ps, raw = sources(folder, pool, cfg)
        # Original CatBoost probabilities implicitly use dialogue_presence.
        neutral = dict(cfg, presence=False, shots=[], e5=False, variant="fast")
        p, x = sources(folder, pool, neutral)
        ps["cat_neutral"], raw["cat_neutral"] = p["cat"], x["cat"]
    mask = np.arange(9)[None, :] < np.array([len(r["opts"]) for r in pool])[:, None]
    record = read(out / "validator.json")
    assert record["signature"] == signature and record["weights"] == digest(
        inputs / "B_validator.pt"
    )
    add_validator(ps, raw, record["values"], mask)
    available = [d.target in r["opts"] for d, r in zip(ds, pool)]
    archived = get("predictions")
    assert archived["ids"] == [d.chat_id for d in ds]
    winner = archived["answers"]["A4:" + "+".join(BASE)]
    pred = {}
    with threadpool_limits(limits=1):
        for name, names in SPECS.items():
            if name == "A0":
                answers = [r["opts"][j] for r, j in zip(pool, ps["qa"].argmax(1))]
                assert answers == archived["answers"]["qa"]
            else:
                answers = stack(pool, ps, raw, names, mask, splits, cfg["ensemble"]["logistic_c"])
            if name == "A5":
                changed = sum(a != b for a, b in zip(winner, answers))
                if changed:
                    raise ValueError(f"Archived winner differs on {changed} rows")
            pred[name] = answers
            print(name, exact_macro_f1(ds, answers)["macro_f1"], flush=True)
    # Standalone QA does not require the E5 shortlist. Keep this separate from A0.
    pred["QA_direct"] = [
        max(q, key=lambda r: r["score"])["text"] if q and max(r["score"] for r in q) > 0 else NONE
        for q in get("qa")
    ]
    reference_f1 = exact_macro_f1(ds, winner)["macro_f1"]
    stats = {}
    for name, p in pred.items():
        m = exact_macro_f1(ds, p)
        m["delta"] = m["macro_f1"] - reference_f1
        m["low"], m["high"] = bootstrap(ds, winner, p, dict(bootstrap=5000), 42)
        for v in ("all", *VERTICALS):
            subset = [i for i, d in enumerate(ds) if v in ("all", d.vertical)]
            rows = [(ds[i].target, winner[i], p[i]) for i in subset]
            m[v] = dict(
                unavailable=sum(not available[i] for i in subset),
                rejected_available=sum(
                    available[i] and ds[i].target != NONE and p[i] == NONE for i in subset
                ),
                wrong_available=sum(
                    available[i] and ds[i].target != NONE and p[i] not in (NONE, ds[i].target)
                    for i in subset
                ),
                fixed=sum(a != t == b for t, a, b in rows),
                broken=sum(a == t != b for t, a, b in rows),
                false=sum(t == NONE != b for t, a, b in rows),
                missed=sum(t != NONE == b for t, a, b in rows),
                wrong=sum(t != NONE and b != NONE and t != b for t, a, b in rows),
            )
        stats[name] = m
    save(out / "metrics.json", stats)
    save(out / "predictions.json", dict(ids=archived["ids"], answers=pred))
    save(
        out / "protocol.json",
        dict(
            signature=signature,
            folds=folds,
            models=dict(SPECS, QA_direct=["qa_unfiltered"]),
            script_sha256=digest(Path(__file__)),
            candidate_count=int(mask.sum() - len(pool)),
            C=cfg["ensemble"]["logistic_c"],
            bootstrap=5000,
            seed=42,
            reference="A5",
            seconds=time.monotonic() - start,
            validator_seconds=record["seconds"],
            validator_sha256=record["weights"],
        ),
    )
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["name", "macro_f1", *VERTICALS, "delta", "low", "high", *stats["A5"]["all"]]
        )
        for name, m in stats.items():
            writer.writerow(
                [
                    name,
                    m["macro_f1"],
                    *[m["by_vertical"][v]["f1"] for v in VERTICALS],
                    m["delta"],
                    m["low"],
                    m["high"],
                    *m["all"].values(),
                ]
            )


if __name__ == "__main__":
    main()

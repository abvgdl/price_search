"""Replay frozen extraction/decoder outputs and score every Pair option with Stage 5."""

import argparse
import gc
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .budget_eval import ranking
from .candidates import generate
from .data import NONE, load_dialogues, write_submission
from .metrics import exact_macro_f1
from .pair_ablation import BASE, splits_for
from .pair_fusion import aligned, analyze, block, crossfit
from .pair_io import group, key, read, save
from .pair_mix import features, sources, stack_predict
from .pair_pool import extend
from .stage4_store import digest


def prepare(inp, split):
    ds = load_dialogues(inp / (split + ".csv"), split == "val")
    folder = inp / split
    pool = read(folder / "candidates.json")
    groups = []
    for d, r, raw, extra in zip(
        ds, pool, generate(ds, "extended"), read(folder / "qa.json"), strict=True
    ):
        assert d.chat_id == r["id"] and group(d) == r["group"]
        r.update(v=d.vertical, target=d.target)
        mentions = {(c.text, c.message_index, c.start, c.end): c for c in extend(d, raw, extra)}
        texts = [c["text"] for c in r["pool"]]
        assert len(texts) == len(set(texts)) and set(texts) == {k[0] for k in mentions}
        assert r["opts"] == [NONE] + texts[:8] and NONE not in texts
        assert texts == [c["text"] for c in sorted(r["pool"], key=lambda x: -x["e5_score"])]
        candidates = []
        for c in r["pool"]:
            t, i, a, b = (c[k] for k in ("text", "message_index", "start", "end"))
            assert not d.messages[i].side and d.messages[i].text[a:b] == t
            assert c["roberta_score"] == max(
                (x["score"] for x in extra if x["text"] == t), default=None
            )
            candidates.append(mentions[t, i, a, b])
        groups.append(candidates[:8])
    mask = np.arange(9)[None, :] < np.array([len(r["opts"]) for r in pool])[:, None]
    enabled = dict(enabled=True)
    cfg = dict(
        variant="full",
        qa=enabled,
        qwen=enabled,
        tlite=enabled,
        shots=["zero"],
        e5=True,
        cat=True,
        presence=True,
    )
    ps, raw = sources(folder, pool, cfg)
    return ds, pool, groups, mask, features(pool, ps, raw, BASE, mask)


def answers(pool, prob):
    return [r["opts"][j] for r, j in zip(pool, prob.argmax(1), strict=True)]


def control(root):
    inp = root / "inputs"
    ds, pool, groups, mask, base = prepare(inp, "val")
    folds = read(inp / "folds.json")
    splits = list(splits_for(pool, folds))
    y = np.zeros_like(mask)
    for i, r in enumerate(pool):
        if r["target"] in r["opts"]:
            y[i, r["opts"].index(r["target"])] = True
    ref = read(inp / "reference.json")
    pred = answers(pool, crossfit(base, mask, y, splits))
    assert ref["ids"] == [d.chat_id for d in ds] and ref["answers"] == pred
    metrics = exact_macro_f1(ds, pred)
    assert abs(metrics["macro_f1"] - 0.9038002365143777) < 1e-10
    metrics.update(
        dialogues=len(ds),
        candidates=int(mask.sum()) - len(ds),
        found=sum(
            d.target != NONE and any(c["text"] == d.target for c in r["pool"])
            for d, r in zip(ds, pool)
        ),
        shortlist=int(y[:, 1:].sum()),
    )
    save(root / "control.json", metrics)
    print("Pair", metrics, flush=True)
    return (ds, pool, groups, mask, base), folds, splits, y, pred


def infer(weights, k, ds, groups):
    from .budget_models import restore, score

    spec, tok, net = restore(weights, k)
    rows = [dict(options=[dict(text=c.text, index=j) for j, c in enumerate(g)]) for g in groups]
    return score(ds, rows, groups, spec, tok, net)


def full(root, weights, split, data):
    ds, pool, groups, mask, base = data
    folder = root / split
    folder.mkdir(exist_ok=True)
    models = read(root / "inputs/models.json")
    cols = [base]
    rows = [r["pool"][:8] for r in pool]
    diagnostics = {}
    if split == "val":
        diagnostics["E5"] = ranking(
            ds, rows, mask[:, 1:], np.tile(np.arange(8, 0, -1), (len(ds), 1))
        )
    for k in ("R3", "V2", "P3", "L2"):
        cache = folder / (k + ".json")
        order = [[dict(text=c.text) for c in g] for g in groups]
        signature = key([models[k]["sha"], split, order])
        if not cache.exists():
            import torch

            start = time.monotonic()
            print(split, k, "start", flush=True)
            values = infer(weights, k, ds, groups)
            gc.collect()
            torch.cuda.empty_cache()
            save(cache, dict(signature=signature, seconds=time.monotonic() - start, values=values))
        report = read(cache)
        assert report["signature"] == signature
        scores, seen = aligned(pool, order, report["values"], k)
        assert seen[:, 1:][mask[:, 1:]].all()
        if k == "L2":
            assert seen[:, 0][mask[:, 1]].all()
        cols.append(block(mask, scores, seen, k))
        print(split, k, round(report["seconds"], 1), "s", flush=True)
        if split == "val":
            if k == "P3":
                cut = read(root / "inputs/presence.json")["cut"]
                positives = np.array([d.target != NONE for d in ds])
                emits = scores[:, 1] >= cut
                diagnostics[k] = dict(
                    cut=cut,
                    tp=int((emits & positives).sum()),
                    fp=int((emits & ~positives).sum()),
                    fn=int((~emits & positives).sum()),
                )
            else:
                diagnostics[k] = ranking(ds, rows, mask[:, 1:], scores[:, 1:])
                if k == "L2":
                    diagnostics["L2_exact"] = exact_macro_f1(ds, answers(pool, scores))
        if k == "R3":
            groups = [
                sorted(g, key=lambda c: -s[r["opts"].index(c.text)])
                for r, g, s in zip(pool, groups, scores)
            ]
            save(folder / "order.json", [[c.text for c in g] for g in groups])
    if split == "val":
        save(root / "components.json", diagnostics)
    return np.column_stack(cols)


def run(root, weights):
    data, folds, splits, y, ref = control(root)
    ds, pool, _, mask, _ = data
    x = full(root, weights, "val", data)
    probs = crossfit(x, mask, y, splits)
    pred = answers(pool, probs)
    save(root / "val/final.json", probs.tolist())
    analyze(ds, pool, splits, ref, dict(Pair=ref, Full=pred), root)
    print((root / "comparison.csv").read_text(), flush=True)
    fit = ~np.isin(np.where(mask)[0], folds["excluded"])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=800))
    model.fit(x[fit], y[mask][fit].astype(int))
    joblib.dump(model, root / "chooser.joblib")
    save(
        root / "selection.json",
        dict(
            policy="Full",
            model_sha=digest(root / "chooser.joblib"),
            rule="argmax over NONE and all options",
            excluded=folds["excluded"],
        ),
    )
    test = prepare(root / "inputs", "test")
    ds, pool, _, mask, _ = test
    probs = stack_predict(model, full(root, weights, "test", test), mask)
    save(root / "test/final.json", probs.tolist())
    output = root / "answer.csv"
    write_submission(output, ds, answers(pool, probs))
    save(root / "submission.json", dict(rows=len(ds), sha256=digest(output)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path, nargs="?")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.weights:
            run(args.root, args.weights)
        else:
            control(args.root)

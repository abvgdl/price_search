"""Fresh inference. Only the historical Pair comparison reads archived predictions."""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .budget_eval import ranking
from .candidates import Candidate
from .data import NONE, load_dialogues, write_submission
from .metrics import exact_macro_f1
from .pair_ablation import BASE, splits_for
from .pair_fusion import aligned, analyze, block, crossfit
from .pair_io import group, read, save
from .pair_mix import features, sources, stack_predict
from .stage4_store import digest


def groups_for(ds, pool):
    groups = []
    for d, r in zip(ds, pool, strict=True):
        assert d.chat_id == r["id"] and group(d) == r["group"]
        g = []
        for c in r["pool"]:
            i, a, b, t = [c[k] for k in ("message_index", "start", "end", "text")]
            assert not d.messages[i].side and d.messages[i].text[a:b] == t
            g.append(Candidate(d.row_id, d.chat_id, i, a, b, t, None, "live"))
        groups.append(g)
    return groups


def shortlist(pool, values):
    for r, s in zip(pool, values, strict=True):
        for c, p in zip(r["pool"], s, strict=True):
            if not 0 <= p <= 1:
                raise ValueError("Invalid R3 score")
            c["r3"] = p
        r["pool"].sort(key=lambda c: -c["r3"])
        r["opts"] = [NONE] + [c["text"] for c in r["pool"][:8]]
        assert len(set(r["opts"])) == len(r["opts"])


def stage(weights, name, ds, groups):
    from .budget_models import restore, score

    spec, tok, net = restore(weights, name)
    if name == "R3":
        spec = dict(spec, k=max(map(len, groups)))
    rows = [dict(options=[dict(text=c.text, index=j) for j, c in enumerate(g)]) for g in groups]
    return score(ds, rows, groups, spec, tok, net)


def finish(root, folder, ds, pool, cfg, validation):
    mask = np.arange(9)[None, :] < np.array([len(r["opts"]) for r in pool])[:, None]
    rows = [r["pool"][:8] for r in pool]
    ps, raw = sources(folder, pool, cfg)
    cols = [features(pool, ps, raw, BASE + ("e5",), mask)]
    diag = {}
    for k in ("R3", "V2", "P3", "L2"):
        vals = [[c["r3"] for c in g] for g in rows] if k == "R3" else read(folder / (k + ".json"))
        s, seen = aligned(pool, rows, vals, k)
        assert seen[:, 1:][mask[:, 1:]].all()
        cols.append(block(mask, s, seen, k))
        if k != "P3":
            ps[k] = s
        elif validation:
            truth = np.array([d.target != NONE for d in ds])
            emit = s[:, 1] >= 0.8
            diag[k] = dict(
                cut=0.8,
                tp=int((truth & emit).sum()),
                fp=int((~truth & emit).sum()),
                fn=int((truth & ~emit).sum()),
            )
    x = np.column_stack(cols)
    if validation:
        y = np.zeros_like(mask)
        for i, (r, d) in enumerate(zip(pool, ds)):
            if d.target in r["opts"]:
                y[i, r["opts"].index(d.target)] = True
        diag["search"] = dict(
            prices=sum(d.target != NONE for d in ds),
            full=sum(
                d.target != NONE and any(c["text"] == d.target for c in r["pool"])
                for d, r in zip(ds, pool)
            ),
            top8=int(y[:, 1:].sum()),
        )
        for k in ("e5", "R3", "V2", "L2", "qwen_zero", "tlite_zero"):
            diag[k] = ranking(ds, rows, mask[:, 1:], ps[k][:, 1:])
            if k in ("L2", "qwen_zero", "tlite_zero"):
                diag[k]["standalone"] = exact_macro_f1(
                    ds, [r["opts"][j] for r, j in zip(pool, ps[k].argmax(1))]
                )
        folds = read(root / "inputs/folds.json")
        splits = list(splits_for(pool, folds))
        scores = crossfit(x, mask, y, splits)
        pred = [r["opts"][j] for r, j in zip(pool, scores.argmax(1))]
        ref = read(root / "inputs/reference.json")
        assert ref["ids"] == [d.chat_id for d in ds]
        analyze(ds, pool, splits, ref["answers"], dict(Pair=ref["answers"], Live=pred), root)
        save(root / "components.json", diag)
        fit = ~np.isin(np.where(mask)[0], folds["excluded"])
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=800))
        model.fit(x[fit], y[mask][fit].astype(int))
        joblib.dump(model, root / "chooser.joblib")
        save(root / "selection.json", dict(policy="Live", sha=digest(root / "chooser.joblib")))
        print((root / "comparison.csv").read_text())
    else:
        assert digest(root / "chooser.joblib") == read(root / "selection.json")["sha"]
        scores = stack_predict(joblib.load(root / "chooser.joblib"), x, mask)
        pred = [r["opts"][j] for r, j in zip(pool, scores.argmax(1))]
        write_submission(root / "answer.csv", ds, pred)
        save(root / "submission.json", dict(rows=len(ds), sha=digest(root / "answer.csv")))
    save(folder / "final.json", scores.tolist())


def run(root, weights, split, phase):
    inp = root / "inputs"
    folder = root / split
    folder.mkdir(exist_ok=True)
    validation = split == "val"
    if not validation and not (root / "selection.json").is_file():
        raise ValueError("Finish validation first")
    ds = load_dialogues(inp / (split + ".csv"), validation)
    cfg = dict(read(root / "config.json"), split=split)
    if phase == "qa":
        from .pair_qa import qa

        save(folder / "qa.json", qa(ds, load_dialogues(inp / "train.csv", True), root, cfg))
    elif phase == "pool":
        from .pair_pool import build

        pool = build(inp, ds, cfg, read(folder / "qa.json"))
        for r in pool:
            for c in r["pool"]:
                del c["mentions"]
        save(folder / "union.json", pool)
    elif phase == "R3":
        pool = read(folder / "union.json")
        shortlist(pool, stage(weights, phase, ds, groups_for(ds, pool)))
        save(folder / "pool.json", pool)
    else:
        pool = read(folder / "pool.json")
        groups = [g[:8] for g in groups_for(ds, pool)]
        assert all(r["opts"] == [NONE] + [c.text for c in g] for r, g in zip(pool, groups))
        if phase in ("V2", "P3", "L2"):
            save(folder / (phase + ".json"), stage(weights, phase, ds, groups))
        elif phase in ("qwen", "tlite"):
            from .pair_llm import score

            score(folder, folder, phase, cfg, [], ds, pool)
        elif phase == "finish":
            finish(root, folder, ds, pool, cfg, validation)
        else:
            raise ValueError(phase)


if __name__ == "__main__":
    root, weights, split, phase = sys.argv[1:]
    start = time.monotonic()
    with threadpool_limits(limits=1):
        run(Path(root), Path(weights), split, phase)
    save(Path(root) / split / (phase + "_done.json"), dict(seconds=time.monotonic() - start))

"""Reproduce the fixed Pair A4 chooser from cached model scores on CPU."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import NONE, load_dialogues, write_submission
from .metrics import exact_macro_f1
from .pair_ablation import BASE, splits_for
from .pair_fusion import crossfit
from .pair_io import group, save
from .pair_mix import features, sources, stack_predict
from .stage4_store import digest

POLICY = "A4:" + "+".join(BASE)
EXPECTED = "83f685afd156faefbc4366a22796632e501618977ba4daabbef13f1970a1c05d"


def validate_menu(dialogue, row):
    if (row["id"], row["group"]) != (dialogue.chat_id, group(dialogue)):
        raise ValueError(f"Dialogue mismatch at row {dialogue.row_id}")
    options = row["opts"]
    if not options or options[0] != NONE or len(options) > 9 or len(set(options)) != len(options):
        raise ValueError(f"Invalid menu at row {dialogue.row_id}")
    if options[1:] != [c["text"] for c in row["pool"][:8]]:
        raise ValueError("Unexpected E5 order")
    for candidate in row["pool"][:8]:
        i, a, b = (candidate[k] for k in ("message_index", "start", "end"))
        if not 0 <= i < len(dialogue.messages):
            raise ValueError("Invalid message index")
        msg = dialogue.messages[i]
        if msg.side or not 0 <= a < b <= len(msg.text) or msg.text[a:b] != candidate["text"]:
            raise ValueError(f"Invalid buyer span at row {dialogue.row_id}")


def design(archive, data, split):
    path = data / f"{split}.csv"
    if digest(path) != json.loads(archive.read("manifest.json"))[path.name]:
        raise ValueError(f"Wrong data for this score archive: {path.name}")
    ds = load_dialogues(path, split == "val")
    prefix = f"{split}/full/"
    pool = json.loads(archive.read(prefix + "pool.json"))
    with TemporaryDirectory() as tmp:
        for name in ("qwen_zero", "tlite_zero"):
            scores = json.loads(archive.read(prefix + name + ".json"))
            save(Path(tmp) / (name + ".json"), scores)
        return matrix(ds, pool, Path(tmp))


def matrix(ds, pool, folder):
    for d, row in zip(ds, pool, strict=True):
        validate_menu(d, row)
        row["v"] = d.vertical

    enabled = {"enabled": True}
    config = dict(
        variant="full",
        qa=enabled,
        qwen=enabled,
        tlite=enabled,
        shots=["zero"],
        cat=True,
        presence=True,
        e5=False,
    )
    for name in ("qwen_zero", "tlite_zero"):
        scores = json.loads((folder / (name + ".json")).read_text())
        for r, row in zip(pool, scores, strict=True):
            if r["id"] != row["id"] or r["opts"] != row["options"]:
                raise ValueError(f"Misaligned decoder outputs: {name}")
    probs, raw = sources(folder, pool, config)
    mask = np.arange(9)[None, :] < np.array([len(r["opts"]) for r in pool])[:, None]
    return ds, pool, mask, features(pool, probs, raw, BASE, mask)


def fit_chooser(ds, pool, mask, x, folds):
    splits = list(splits_for(pool, folds))
    y = np.zeros_like(mask)
    for i, (d, r) in enumerate(zip(ds, pool)):
        if d.target in r["opts"]:
            y[i, r["opts"].index(d.target)] = True
    oof = decode(pool, crossfit(x, mask, y, splits))
    metrics = exact_macro_f1(ds, oof)
    fit = ~np.isin(np.where(mask)[0], folds["excluded"])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=800))
    model.fit(x[fit], y[mask][fit].astype(int))
    return model, metrics, oof


def decode(pool, scores):
    return [r["opts"][j] for r, j in zip(pool, scores.argmax(1), strict=True)]


def run(report, data, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    with ZipFile(report) as archive, threadpool_limits(limits=1):
        ds, pool, mask, x = design(archive, data, "val")
        folds = json.loads(archive.read("val/full/folds.json"))
        model, metrics, _ = fit_chooser(ds, pool, mask, x, folds)
        test, options, valid, inputs = design(archive, data, "test")
        predictions = decode(options, stack_predict(model, inputs, valid))

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        path = Path(temp) / "answer.csv"
        write_submission(path, test, predictions)
        sha = digest(path)
        if sha != EXPECTED:
            raise ValueError(f"Submission differs from Pair A4: {sha}")
        path.replace(output / "answer.csv")
    result = dict(
        policy=POLICY,
        val=metrics,
        rows=len(test),
        prices=sum(p != NONE for p in predictions),
        sha256=sha,
    )
    save(output / "metrics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("pair_scores.zip"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/pair_a4"))
    run(**vars(parser.parse_args()))

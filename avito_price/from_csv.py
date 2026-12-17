"""Train and evaluate the fixed Pair A4 pipeline from the three assignment CSVs."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .candidates import generate
from .data import NONE, VERTICALS, load_dialogues, write_submission
from .dialogue_presence import fit_dialogue_presence
from .final import EXPECTED, POLICY, decode, fit_chooser, matrix
from .pair_io import group, read, save
from .pair_mix import stack_predict
from .ranking import CatBoostScorer
from .stage4_store import digest

CONF = Path(__file__).parent / "conf"
DECODERS = ("qwen", "tlite")


def config():
    cfg = yaml.safe_load((CONF / "pair.yaml").read_text())
    cfg.update(variant="full", fresh=True, shots=["zero"], examples=[], refit_cat=False)
    cfg["encoder"] = dict(
        model="intfloat/multilingual-e5-small",
        revision="4a4cddf9cf6d77a61cc1c73f824ec2127773db85",
        device="cuda",
        threads=4,
        bf16=True,
        max_length=256,
        batch_size=32,
        learning_rate=2e-5,
        epochs=10,
    )
    cfg["cat_params"] = yaml.safe_load((CONF / "baseline.yaml").read_text())["model"]
    cfg["presence_params"] = dict(c=1.0, min_df=3)
    return cfg


def fit_cpu(root, train, cfg):
    groups = generate(train, "extended")
    cat = CatBoostScorer(cfg["cat_params"], cfg["seed"])
    cat.fit(train, groups)
    cat.model.save_model(str(root / "model.cbm"))
    classifier = fit_dialogue_presence(train, cfg["presence_params"], cfg["seed"])
    joblib.dump(classifier, root / "dialogue_presence.joblib")


def fit_e5(root, train, cfg):
    from .encoder_ranker import (
        competitive_examples,
        encode_dialogue_candidates,
        fit_ranker,
        load_tokenizer,
        select_device,
    )

    settings = cfg["encoder"]
    tok = load_tokenizer(settings["model"], settings["revision"])
    pairs = []
    for d, cs, labels in competitive_examples(train, generate(train, "extended")):
        pairs.extend(
            zip(encode_dialogue_candidates(d, cs, tok, settings["max_length"]), labels, strict=True)
        )
    net, loss = fit_ranker(tok, pairs, settings, cfg["seed"], select_device(settings))
    net.save_pretrained(root / "checkpoint", safe_serialization=True)
    tok.save_pretrained(root / "checkpoint")
    save(root / "e5_fit.json", dict(examples=len(pairs), loss=loss))


def split_groups(train, val, seed):
    seen = {group(d) for d in train}
    groups = [group(d) for d in val]
    strata = [2 * VERTICALS.index(d.vertical) + int(d.target != NONE) for d in val]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    return dict(
        outer=[test.tolist() for _, test in cv.split(np.arange(len(val)), strata, groups)],
        excluded=[i for i, g in enumerate(groups) if g in seen],
    )


def worker(root, data, phase):
    cfg = config()
    if phase in ("cpu", "e5"):
        train = load_dialogues(data / "train.csv", True)
        return (fit_cpu if phase == "cpu" else fit_e5)(root, train, cfg)
    split, step = phase.split("_")
    cfg["split"] = split
    folder = root / split / "full"
    folder.mkdir(parents=True, exist_ok=True)
    ds = load_dialogues(data / f"{split}.csv", phase == "val_fit")
    if step == "qa":
        from .pair_qa import qa

        save(folder / "qa.json", qa(ds, load_dialogues(data / "train.csv", True), root, cfg))
        return
    if step == "pool":
        from .pair_pool import build

        pool = build(root, ds, cfg, read(folder / "qa.json"))
        for row in pool:
            for candidate in row["pool"]:
                candidate.pop("mentions")
        save(folder / "pool.json", pool)
        return
    pool = read(folder / "pool.json")
    if step in DECODERS:
        from .pair_llm import score

        score(root, folder, step, cfg, [], ds, pool)
        return
    with threadpool_limits(limits=1):
        inputs = matrix(ds, pool, folder)
        if phase == "val_fit":
            folds = split_groups(load_dialogues(data / "train.csv", True), ds, cfg["seed"])
            model, metrics, oof = fit_chooser(*inputs, folds)
            joblib.dump(model, root / "chooser.joblib")
            save(folder / "folds.json", folds)
            save(folder / "oof.json", oof)
            save(root / "selection.json", dict(policy=POLICY, val=metrics))
            print(metrics)
        elif phase == "test_predict":
            _, _, mask, x = inputs
            model = joblib.load(root / "chooser.joblib")
            pred = decode(pool, stack_predict(model, x, mask))
            tmp = root / "answer.partial.csv"
            write_submission(tmp, ds, pred)
            sha = digest(tmp)
            tmp.replace(root / "answer.csv")
            result = dict(
                read(root / "selection.json"),
                rows=len(ds),
                prices=sum(p != NONE for p in pred),
                sha256=sha,
                matches_historical_submission=sha == EXPECTED,
            )
            save(root / "metrics.json", result)
            print(result)
        else:
            raise ValueError(phase)


PHASES = [
    "cpu",
    "e5",
    "val_qa",
    "val_pool",
    "val_qwen",
    "val_tlite",
    "val_fit",
    "test_qa",
    "test_pool",
    "test_qwen",
    "test_tlite",
    "test_predict",
]


def run(root, data, decoder_python):
    import fcntl

    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "run.json"
        identity = dict(
            config=config(),
            train=digest(data / "train.csv"),
            val=digest(data / "val.csv"),
            code={p.name: digest(p) for p in CONF.parent.glob("*.py")},
        )
        if manifest.exists():
            if read(manifest) != identity:
                raise ValueError("CSV or code changed. Choose a new --output directory.")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise FileExistsError(root)
        else:
            save(manifest, identity)
        times = root / "seconds.json"
        done = read(times) if times.exists() else {}
        for phase in PHASES:
            if phase == "test_qa":
                test_hash = digest(data / "test.csv")
                stamp = root / "test_sha256.json"
                if stamp.exists() and read(stamp) != test_hash:
                    raise ValueError("test.csv changed. Choose a new --output directory.")
                save(stamp, test_hash)
            if phase in done:
                print(phase, "already complete", flush=True)
                continue
            python = decoder_python if phase.split("_")[-1] in DECODERS else sys.executable
            start = time.monotonic()
            print("Starting", phase, flush=True)
            subprocess.run(
                [
                    python,
                    "-u",
                    "-m",
                    "avito_price.from_csv",
                    "--worker",
                    phase,
                    "--data",
                    data,
                    "--output",
                    root,
                ],
                check=True,
            )
            done[phase] = time.monotonic() - start
            save(times, done)
        if digest(root / "answer.csv") != read(root / "metrics.json")["sha256"]:
            raise ValueError("answer.csv changed")
        print(root / "answer.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/pair_from_csv"))
    parser.add_argument("--decoder-python", default=".venv-decoder/bin/python")
    parser.add_argument("--worker", choices=PHASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.output, args.data, args.worker)
    else:
        run(args.output, args.data, args.decoder_python)

"""Standalone search comparison. Each phase runs in a separate process."""

import csv
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path

from .data import VERTICALS, load_dialogues, write_submission
from .metrics import exact_macro_f1
from .pair_io import group, read, save
from .search_eval import VARIANTS, evaluate, summarize
from .search_score import predict
from .stage4_store import digest


def train_split(inp, val):
    train = load_dialogues(inp / "train.csv", True)
    # Keep NONE and missed prices. Remove duplicates of validation dialogues.
    excluded = {group(d) for d in val}
    return [d for d in train if group(d) not in excluded]


def extract(folder, ds, kind, split):
    from .pair_qa import qa

    path = folder / f"{split}_{kind}.json"
    if path.exists():
        return read(path)
    config = read(folder / "config.json")
    train = train_split(folder / "inputs", ds) if split == "val" else []
    if split == "test" and not (folder / kind / "complete.json").exists():
        raise ValueError("Missing trained generator")
    # Never expose validation targets to the extractor, even for token alignment.
    candidates = qa(
        [replace(d, target=None) for d in ds],
        train,
        folder,
        dict(config, split=split, export_model=True),
        kind,
    )
    save(path, candidates)
    if split == "val":
        # Best weights were verified by the trainer before decoding.
        for name in ("resume-0.pt", "resume-1.pt", "resume.json"):
            (folder / kind / name).unlink(missing_ok=True)
    return candidates


def reference(inp, ds):
    archived = read(inp / "baseline.json")
    assert archived["ids"] == [d.chat_id for d in ds]
    return archived["answers"]


def control(folder, ds):
    ref = reference(folder / "inputs", ds)
    rows = predict(folder, ds, {}, ["G0"])["G0"]
    answers = [r["answer"] for r in rows]
    raw = [
        r["order"][0]["text"] if r["order"] and r["recomputed_b"] >= 0.36 else "NONE" for r in rows
    ]
    metrics = dict(
        raw=exact_macro_f1(ds, raw),
        raw_changed=sum(a != b for a, b in zip(raw, ref)),
        replay=exact_macro_f1(ds, answers),
        archived=exact_macro_f1(ds, ref),
        changed=sum(a != b for a, b in zip(answers, ref)),
        search=summarize(ds, rows, rows, "all"),
    )
    save(folder / "control.json", metrics)
    save(folder / "control_rows.json", rows)
    print(metrics)
    if metrics["changed"] or metrics["raw_changed"] > len(ds) * 0.01:
        raise ValueError("Frozen control mismatch. Check control.json and input versions.")


def compare(folder, ds):
    sources = {k: read(folder / f"val_{k}.json") for k in ("qa", "ner")}
    variants = predict(folder, ds, sources, VARIANTS)
    assert variants["G0"] == read(folder / "control_rows.json")
    save(folder / "predictions.json", variants)
    metrics = evaluate(ds, variants, reference(folder / "inputs", ds))
    save(folder / "metrics.json", metrics)
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "name",
                "sources",
                "macro_f1",
                *VERTICALS,
                "delta",
                "low",
                "high",
                *metrics["G0"]["search"]["all"],
            ]
        )
        for name, m in metrics.items():
            writer.writerow(
                [
                    name,
                    "+".join(VARIANTS[name]),
                    m["macro_f1"],
                    *(m["by_vertical"][v]["f1"] for v in VERTICALS),
                    m["delta"],
                    *m["ci"],
                    *m["search"]["all"].values(),
                ]
            )
            print(name, VARIANTS[name], m["macro_f1"], m["ci"], m["search"]["all"])
    accepted = [n for n, m in metrics.items() if min(m["ci"][0], m["ci_archived"][0]) > 0]

    def best(names):
        return max(names, key=lambda n: metrics[n]["macro_f1"])

    policy = dict(primary=best(accepted) if accepted else "G0", leader=best(metrics))
    print(policy)
    save(folder / "selection.json", policy)


def submit(folder):
    policy = read(folder / "selection.json")
    inp = folder / "inputs"
    ds = load_dialogues(inp / "test.csv", False)
    names = list(dict.fromkeys(policy.values()))
    sources = {
        k: extract(folder, ds, k, "test")
        for k in ("qa", "ner")
        if any(k in VARIANTS[n] for n in names)
    }
    neural = [n for n in names if n != "G0"]
    ranked = predict(folder, ds, sources, neural) if neural else {}
    submission = {}
    for filename, name in zip(("answer.csv", "answer_best_val.csv"), names):
        if name == "G0":
            with (inp / "answer.csv").open(encoding="utf-8") as stream:
                original = list(csv.DictReader(stream))
            assert [r["chat_id"] for r in original] == [d.chat_id for d in ds]
            pred = [r["target_price"] for r in original]
        else:
            pred = [r["answer"] for r in ranked[name]]
        write_submission(folder / filename, ds, pred)
        submission[filename] = dict(name=name, sha256=digest(folder / filename), rows=len(ds))
    save(folder / "submission.json", submission)


def export(folder):
    for name in read(folder / "submission.json"):
        assert digest(folder / name) == read(folder / "submission.json")[name]["sha256"]
    for kind in ("qa", "ner"):
        assert digest(folder / kind / "best.pt") == read(folder / kind / "complete.json")["sha"]
    for name, patterns in [
        (
            "report",
            [
                "*.json",
                "*.csv",
                "logs/*.log",
                "source.zip",
                "inputs/manifest.json",
                "qa/*.json",
                "ner/*.json",
            ],
        ),
        (
            "weights",
            [
                "qa/best.pt",
                "ner/best.pt",
                "*/architecture/*json",
                "qa/architecture/*",
                "ner/architecture/*",
                "inputs/tokenizer/*",
                "inputs/checkpoint/model.safetensors",
                "inputs/B_validator.pt",
                "config.json",
            ],
        ),
    ]:
        archive = folder / f"search_{name}.zip"
        tmp = archive.with_suffix(".tmp")
        paths = {p for pattern in patterns for p in folder.glob(pattern) if p.is_file()}
        with zipfile.ZipFile(
            tmp, "w", zipfile.ZIP_DEFLATED if name == "report" else zipfile.ZIP_STORED
        ) as z:
            for path in sorted(paths):
                z.write(path, path.relative_to(folder))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP verification failed")
        tmp.replace(archive)
        print(archive)


def run(folder, phase):
    import torch

    assert read(folder / "config.json")["threshold"] == 0.36
    start = time.monotonic()
    if phase == "export":
        export(folder)
        return
    if phase == "submit":
        submit(folder)
    else:
        ds = load_dialogues(folder / "inputs/val.csv", True)
        if phase == "control":
            control(folder, ds)
        elif phase in ("qa", "ner"):
            extract(folder, ds, phase, "val")
        elif phase == "compare":
            compare(folder, ds)
        else:
            raise ValueError(phase)
    save(
        folder / f"time_{phase}.json",
        dict(
            seconds=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            torch=torch.__version__,
            device=torch.cuda.get_device_name(),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])

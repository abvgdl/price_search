"""Orchestrate independent Pair and Stage 5 runtimes on one GPU."""

import json
import shutil
import time
from zipfile import ZIP_DEFLATED, ZipFile

from end2end_runner import find_weights
from supervisor import process, read, setup, sha, write

QA_SHA = "a2c46161ecd03fb4cf54363d16d09c22e5427c1c6b6acd2366c2e31ff9345b4c"


def prepare(volume, root, override, archive, manifest, revision):
    identity = dict(source=sha(root / "source.zip"), manifest=manifest, revision=revision)
    if (root / "identity.json").exists() and read(root / "identity.json") != identity:
        raise ValueError("Изменились входы или код. Выберите новый RUN.")
    write(root / "identity.json", identity)
    inp = root / "inputs"
    inp.mkdir(exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    with ZipFile(archive) as z:
        if json.loads(z.read("manifest.json")) != manifest:
            raise ValueError("Неверный live_inputs.zip")
        for name, h in manifest.items():
            dest = inp / name
            if dest.exists() and sha(dest) == h:
                continue
            dest.parent.mkdir(exist_ok=True, parents=True)
            with z.open(name) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, 2**20)
            if sha(dest) != h:
                raise ValueError(name)
    weights = find_weights(volume, root, override)
    print("Stage 5", weights)
    qa = root / "qa"
    qa.mkdir(exist_ok=True)
    if not (qa / "complete.json").exists() and not (qa / "resume.json").exists():
        for path in volume.rglob("qa/best.pt"):
            if path.parent != qa and sha(path) == QA_SHA:
                shutil.copyfile(path, qa / "best.pt")
                write(qa / "complete.json", dict(sha=QA_SHA, origin=str(path)))
                break
    print(
        "QA", read(qa / "complete.json") if (qa / "complete.json").exists() else "обучение на train"
    )
    return weights


def run(volume, root, weights, lock, python, env, logged):
    deadline = time.time() + 8 * 3600
    stage_env = setup(root, volume, lock, deadline)
    stage_env["HF_HUB_OFFLINE"] = "1"
    for split in ("val", "test"):
        for phase in ("qa", "pool", "R3", "V2", "P3", "L2", "qwen", "tlite", "finish"):
            tag = split + "_" + phase
            marker = root / split / (phase + "_done.json")
            if marker.exists():
                print("Готово", tag, read(marker))
                continue
            args = [str(root), str(weights), split, phase]
            write(root / "status.json", dict(phase=tag, started=time.time()))
            if phase in ("R3", "V2", "P3", "L2"):
                process(root, stage_env, lock, tag, ["-u", "launch.py", *args], deadline)
            else:
                logged([python, "-u", "-m", "avito_price.live", *args], tag)
            assert marker.is_file()
        if split == "val":
            print((root / "comparison.csv").read_text())
            archive_report(root, "validation.zip")
    assert sha(root / "answer.csv") == read(root / "submission.json")["sha"]
    target = archive_report(root, "live_report.zip")
    write(root / "complete.json", dict(report=sha(target), **read(root / "submission.json")))
    write(root / "status.json", dict(phase="complete"))
    print(target, root / "answer.csv")


def archive_report(root, name):
    tmp = root / "report.tmp"
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for pattern in (
            "*.json",
            "*.csv",
            "*.joblib",
            "source.zip",
            "logs/*.log",
            "val/*.json",
            "test/*.json",
            "inputs/models.json",
            "inputs/folds.json",
            "qa/complete.json",
            "qa/alignment.json",
        ):
            for path in root.glob(pattern):
                if path.name not in ("complete.json", "status.json") or path.parent != root:
                    z.write(path, str(path.relative_to(root)))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
    target = root / name
    tmp.replace(target)
    return target

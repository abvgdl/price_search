"""Portable runner for the fixed Pair split. Called from Jupyter."""

import hashlib
import json
import shutil
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from supervisor import process, read, setup, sha, write


def find_weights(volume, root, override):
    expected = read(root / "inputs/models.json")
    restored = root / "restored"

    def matches(info, k):
        return all(info[x] == expected[k][x] for x in ("sha", "spec"))

    def valid(p):
        for k in expected:
            d = p / "models" / k
            if not all(
                (d / f).is_file()
                for f in (
                    "trained.json",
                    "best.pt",
                    "architecture/config.json",
                    "architecture/tokenizer.json",
                )
            ):
                return False
            if not matches(read(d / "trained.json"), k) or sha(d / "best.pt") != expected[k]["sha"]:
                return False
        return True

    if override:
        p = Path(override).expanduser().resolve(strict=True)
        choices = [p.parent if p.name == "models" else p]
    else:
        choices = [volume / "runs/stage5/stage5_v2", volume]
        choices += [p.parents[2] for p in volume.rglob("models/R3/trained.json")]
        choices += sorted(volume.rglob("stage5_weights.zip"))
    for p in dict.fromkeys([restored] + choices):
        if p.is_dir() and valid(p):
            return p
        if not p.is_file():
            continue
        with ZipFile(p) as z:
            if not all(
                f"models/{k}/trained.json" in z.namelist()
                and matches(json.loads(z.read(f"models/{k}/trained.json")), k)
                for k in expected
            ):
                continue
            print("Извлекаю", list(expected), "из", p, flush=True)
            for name in z.namelist():
                parts = name.split("/")
                if len(parts) not in (3, 4) or parts[0] != "models" or parts[1] not in expected:
                    continue
                if parts[2:] not in (["best.pt"], ["trained.json"]) and not (
                    len(parts) == 4
                    and parts[2] == "architecture"
                    and parts[3] not in ("", ".", "..")
                ):
                    continue
                dest = restored / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".tmp")
                with z.open(name) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, 2**20)
                tmp.replace(dest)
            if valid(restored):
                return restored
    raise FileNotFoundError(
        f"Нужны исходные {list(expected)} из stage5_v2. Проверьте WEIGHTS и SHA в inputs/models.json."
    )


def run(volume, root, lock, override, archive, manifest, revision):
    start = time.time()
    inp = root / "inputs"
    (root / "logs").mkdir(exist_ok=True)
    identity = dict(code=sha(root / "source.zip"), manifest=manifest, revision=revision)
    if (root / "identity.json").exists() and read(root / "identity.json") != identity:
        raise ValueError("Изменились входы или код. Выберите новый RUN.")
    write(root / "identity.json", identity)
    with ZipFile(archive) as z:
        assert hashlib.sha256(z.read("manifest.json")).hexdigest() == manifest
        for name, h in json.loads(z.read("manifest.json")).items():
            data = z.read(name)
            assert hashlib.sha256(data).hexdigest() == h
            path = inp / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    weights = find_weights(volume, root, override)
    print("Проверены веса", weights, flush=True)
    deadline = start + 8 * 3600
    env = setup(root, volume, lock, deadline)
    env["HF_HUB_OFFLINE"] = "1"
    process(root, env, lock, "full", ["-u", "launch.py", str(root), str(weights)], deadline)
    assert sha(root / "answer.csv") == read(root / "submission.json")["sha256"]
    write(root / "timing.json", dict(session_seconds=time.time() - start))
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
            "inputs/origin.json",
            "inputs/folds.json",
            "inputs/*/candidates.json",
        ):
            for path in root.glob(pattern):
                if path.name != "complete.json":
                    z.write(path, str(path.relative_to(root)))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
    target = root / "end2end_report.zip"
    tmp.replace(target)
    write(root / "complete.json", dict(archive=sha(target), **read(root / "submission.json")))
    print((root / "comparison.csv").read_text(), root / "answer.csv", target, sep="\n")

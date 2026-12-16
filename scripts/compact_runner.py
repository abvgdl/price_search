import hashlib
import json
import time
from zipfile import ZIP_DEFLATED, ZipFile

from end2end_runner import find_weights
from supervisor import process, read, setup, sha, write


def run(volume, root, lock, override, archive, manifest, revision):
    start = time.time()
    inp = root / "inputs"
    inp.mkdir(exist_ok=True)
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
            (inp / name).write_bytes(data)
    weights = find_weights(volume, root, override)
    print("Проверены Q1, R3, L2", weights, flush=True)
    deadline = start + 8 * 3600
    env = setup(root, volume, lock, deadline)
    env["HF_HUB_OFFLINE"] = "1"
    process(root, env, lock, "compact", ["-u", "launch.py", str(root), str(weights)], deadline)
    assert sha(root / "answer.csv") == read(root / "submission.json")["sha"]
    write(root / "timing.json", dict(session_seconds=time.time() - start))
    tmp = root / "report.tmp"
    for name, patterns in [
        ("compact_report", ["*.json", "*.csv", "source.zip", "logs/*.log", "*/*.json"]),
        (
            "compact_weights",
            [
                "*_refit/best.pt",
                "*_refit/trained.json",
                "selection.json",
                "inputs/models.json",
                "source.zip",
            ],
        ),
    ]:
        with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=1) as z:
            for pattern in patterns:
                for path in root.glob(pattern):
                    if path.name != "complete.json":
                        z.write(path, str(path.relative_to(root)))
        with ZipFile(tmp) as z:
            assert z.testzip() is None
        tmp.replace(root / (name + ".zip"))
    write(
        root / "complete.json",
        dict(report=sha(root / "compact_report.zip"), **read(root / "submission.json")),
    )
    for split, m in read(root / "metrics.json").items():
        print(split, {k: round(v["macro_f1"], 5) for k, v in m["models"].items()})

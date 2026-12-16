"""Private raw inputs, fitted estimators and evaluation-only Pair reference."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def pack(pair, metadata, output):
    hashes = {}
    tmp = output.with_suffix(".tmp")
    with ZipFile(pair) as src, ZipFile(metadata) as meta, ZipFile(tmp, "w", ZIP_DEFLATED) as out:
        known = json.loads(meta.read("manifest.json"))
        for name in src.namelist():
            if name in (
                "train.csv",
                "val.csv",
                "test.csv",
                "model.cbm",
                "dialogue_presence.joblib",
            ) or name.startswith("checkpoint/"):
                b = src.read(name)
                hashes[name] = hashlib.sha256(b).hexdigest()
                if name in known:
                    assert hashes[name] == known[name]
                out.writestr(name, b)
        for name in ("folds.json", "reference.json", "models.json"):
            b = meta.read(name)
            hashes[name] = hashlib.sha256(b).hexdigest()
            out.writestr(name, b)
        out.writestr("manifest.json", json.dumps(hashes, sort_keys=True))
    tmp.replace(output)


if __name__ == "__main__":
    pack(*map(Path, sys.argv[1:]))

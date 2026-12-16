"""One writer per task. Commit a checkpoint only after its payload is durable."""

import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


class Store:
    def __init__(self, root, prefix):
        self.root = Path(root) / prefix
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, name, writer):
        path = self.root / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        writer(tmp)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        tmp.replace(path)
        return path

    def save_json(self, name, obj):
        return self.put(
            name, lambda p: p.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
        )

    def read(self, name):
        path = self.root / name
        return json.loads(path.read_text()) if path.exists() else None

    def checkpoint(self, job, epoch, writer):
        name = f"{job}-{epoch % 2}.pt"
        path = self.put(name, writer)
        self.save_json(job + ".json", dict(epoch=epoch, file=name, sha256=digest(path)))

    def restore(self, job):
        info = self.read(job + ".json")
        if not info:
            return None
        name = info["file"]
        if name != f"{job}-{info['epoch'] % 2}.pt":
            raise ValueError("Invalid checkpoint manifest")
        path = self.root / name
        if digest(path) != info["sha256"]:
            raise ValueError(f"Corrupt checkpoint: {name}")
        return path

"""Pack only raw splits, checkpoint identities and the Live validation control."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def pack(stage, live, data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with ZipFile(stage) as src, ZipFile(live) as ref, ZipFile(out, "w", ZIP_DEFLATED) as z:

        def put(name, b):
            hashes[name] = hashlib.sha256(b).hexdigest()
            z.writestr(name, b)

        def dump(name, x):
            put(name + ".json", json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode())

        manifest = json.loads(src.read("inputs/manifest.json"))
        for name in ("train.csv", "val.csv", "test.csv"):
            put(name, (data / name).read_bytes())
            assert hashes[name] == manifest[name]
        assert json.loads(src.read("pool_policy.json"))["main"] == "Q1"
        dump(
            "models",
            {k: json.loads(src.read("models/" + k + "/trained.json")) for k in ("Q1", "R3", "L2")},
        )
        put("split.json", src.read("split.json"))
        rows = json.loads(ref.read("val/pool.json"))
        keys = ("text", "message_index", "start", "end", "r3", "source", "roberta_score")
        dump(
            "live",
            dict(
                ids=[r["id"] for r in rows],
                rows=[[{k: c[k] for k in keys} for c in r["pool"][:8]] for r in rows],
                scores=json.loads(ref.read("val/L2.json")),
                answers=json.loads(ref.read("predictions.json"))["answers"],
            ),
        )
        z.writestr("manifest.json", json.dumps(hashes, sort_keys=True))


if __name__ == "__main__":
    pack(*map(Path, sys.argv[1:]))

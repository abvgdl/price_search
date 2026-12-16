"""Pack only split inputs, locked model identities and unchanged first-stage outputs."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def pack(pair, stage, data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    hashes = {}
    with ZipFile(pair) as old, ZipFile(stage) as new, ZipFile(tmp, "w", ZIP_DEFLATED) as z:

        def put(name, b):
            z.writestr(name, b)
            hashes[name] = hashlib.sha256(b).hexdigest()

        def dump(name, x):
            put(name + ".json", json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode())

        identities = {
            k: json.loads(new.read("models/" + k + "/trained.json"))
            for k in ("R3", "V2", "P3", "L2")
        }
        dump("models", identities)
        dump("presence", json.loads(new.read("diagnostics.json"))["P3"])
        dump("folds", json.loads(old.read("val/full/folds.json")))
        key = json.loads(old.read("selection.json"))["name"]
        pred = json.loads(old.read("val/full/predictions.json"))
        dump("reference", dict(name=key, ids=pred["ids"], answers=pred["answers"][key]))
        for split in ("val", "test"):

            def get(name):
                return json.loads(old.read(split + "/full/" + name + ".json"))

            filename = split + ".csv"
            put(filename, (data / filename).read_bytes())
            assert hashes[filename] == json.loads(old.read("manifest.json"))[filename]
            assert hashes[filename] == json.loads(new.read("inputs/manifest.json"))[filename]
            put(split + "/qa.json", old.read(split + "/full/qa.json"))
            rows = []
            for r in get("pool"):
                keep = [
                    {
                        k: c[k]
                        for k in (
                            "text",
                            "message_index",
                            "start",
                            "end",
                            "source",
                            "roberta_score",
                            "e5_score",
                            "catboost_score",
                        )
                    }
                    for c in r["pool"]
                ]
                rows.append(dict(id=r["id"], group=r["group"], p=r["p"], pool=keep, opts=r["opts"]))
            dump(split + "/candidates", rows)
            for tag in ("qwen_zero", "tlite_zero"):
                dump(
                    split + "/" + tag,
                    [{k: r[k] for k in ("id", "options", "logits", "p")} for r in get(tag)],
                )
        dump(
            "origin",
            dict(
                pair=key,
                stage=json.loads(new.read("config.json"))["git"],
                decoders={k: get("config")["config"][k] for k in ("qwen", "tlite", "prompt")},
            ),
        )
        z.writestr("manifest.json", json.dumps(hashes, sort_keys=True))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(out)
    print(out, out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pair", "stage", "data", "out"):
        p.add_argument(k, type=Path)
    pack(**vars(p.parse_args()))

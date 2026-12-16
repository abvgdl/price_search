"""Private archive for the eight-hour notebook. Never ship decoder scores."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def pack(inputs, report, destination):
    destination.parent.mkdir(exist_ok=True, parents=True)
    tmp = destination.with_suffix(".tmp")
    hashes = {}
    with ZipFile(inputs) as src, ZipFile(report) as pair, ZipFile(tmp, "w", ZIP_DEFLATED) as out:
        original = json.loads(src.read("manifest.json"))
        manifest = json.loads(pair.read("manifest.json"))

        def put(name, data):
            hashes[name] = hashlib.sha256(data).hexdigest()
            out.writestr(name, data)

        for k in ("train.csv", "val.csv", "test.csv"):
            assert original[k] == manifest[k]
        for k in original:
            if (
                k.endswith((".pt", ".safetensors"))
                or k.startswith(("tokenizer/", "architecture/"))
                or k in ("val.csv", "test.csv", "train.csv")
            ):
                put(k, src.read(k))
                assert hashes[k] == original[k]
        for split in ("val", "test"):
            put("Q0_" + split + ".json", pair.read(split + "/full/qa.json"))
        put("Q0_info.json", pair.read("qa/complete.json"))
        out.writestr("manifest.json", json.dumps(hashes, sort_keys=True))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(destination)
    print(destination, destination.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "report", "destination"):
        p.add_argument(name, type=Path)
    pack(**vars(p.parse_args()))

"""Create a private CPU replay archive without raw conversations or gold labels."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def export(report, output):
    with ZipFile(report) as src, ZipFile(output, "x", ZIP_DEFLATED) as dst:

        def save(name, data):
            dst.writestr(name, json.dumps(data, ensure_ascii=False, separators=(",", ":")))

        manifest = json.loads(src.read("manifest.json"))
        save("manifest.json", {k: manifest[k] for k in ("val.csv", "test.csv")})
        dst.writestr("val/full/folds.json", src.read("val/full/folds.json"))
        for split in ("val", "test"):
            folder = split + "/full/"
            rows = json.loads(src.read(folder + "pool.json"))
            keys = (
                "text",
                "source",
                "roberta_score",
                "catboost_score",
                "message_index",
                "start",
                "end",
            )
            save(
                folder + "pool.json",
                [
                    dict(
                        id=r["id"],
                        group=r["group"],
                        p=r["p"],
                        opts=r["opts"],
                        pool=[{k: c[k] for k in keys} for c in r["pool"][:8]],
                    )
                    for r in rows
                ],
            )
            for name in ("qwen_zero.json", "tlite_zero.json"):
                scores = json.loads(src.read(folder + name))
                save(
                    folder + name,
                    [{k: s[k] for k in ("id", "options", "logits", "p")} for s in scores],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    export(**vars(parser.parse_args()))

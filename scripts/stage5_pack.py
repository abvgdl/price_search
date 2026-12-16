"""Private ZIP, built after stage5_prepare. Never publish this file."""

import json
import shutil
import sys
import zipfile
from pathlib import Path

from avito_price.stage4_store import digest

root, work = map(Path, sys.argv[1:])
out = root / "runs/stage5"
out.mkdir(parents=True, exist_ok=True)
for f in ["train.csv", "val.csv", "test.csv"]:
    shutil.copyfile(root / "data" / f, work / f)
with zipfile.ZipFile(work / "stage4_report.zip") as z:
    p = json.loads(z.read("predictions.json"))
    (work / "baseline.json").write_text(
        json.dumps(dict(ids=p["chat_id"], answers=p["predictions"]["B_validator"]))
    )
with zipfile.ZipFile(root / "encoder_checkpoint.zip") as z:
    z.extract("checkpoint/model.safetensors", work)
assert (
    digest(work / "checkpoint/model.safetensors")
    == "2e67d60c987ab074b825398a9afd9844d6ec9fbdb7b3583025365b94f74b3294"
)
paths = [
    "train.csv",
    "val.csv",
    "test.csv",
    "ranked.json",
    "B_validator.pt",
    "architecture/config.json",
    "answer.csv",
    "test_scores.csv",
    "baseline.json",
    "checkpoint/model.safetensors",
]
paths.extend(str(f.relative_to(work)) for f in (work / "tokenizer").glob("*") if f.is_file())
manifest = {f: digest(work / f) for f in paths}
(work / "manifest.json").write_text(json.dumps(manifest))
with zipfile.ZipFile(out / "stage5_inputs.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    for f in paths + ["manifest.json"]:
        z.write(work / f, f)

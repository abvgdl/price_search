"""Pack only explicit private inputs. The separate code notebook pins the archive digest."""

import sys
import zipfile
from pathlib import Path

data, checkpoint, output = map(Path, sys.argv[1:])
with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
    for name in [
        "manifest.json",
        "control.json",
        "control_metrics.json",
        "train.csv",
        "val.csv",
        "test.csv",
        "model.cbm",
        "dialogue_presence.joblib",
        "baseline.csv",
    ]:
        z.write(data / name, name)
    with zipfile.ZipFile(checkpoint) as w:
        for i in w.namelist():
            if i.startswith("checkpoint/") and not i.endswith("/"):
                z.writestr(i, w.read(i))

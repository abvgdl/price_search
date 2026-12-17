import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts.final_notebook import NOTEBOOK, payload


class FinalNotebookTest(unittest.TestCase):
    def test_self_contained_launch(self):
        nb = json.loads(NOTEBOOK.read_text())
        cells = {c["id"]: "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            volume = work / "persistent_volume"
            volume.mkdir()
            for filename in ("train.csv", "val.csv", "test.csv"):
                (work / filename).touch()
            state = {}
            with patch.object(Path, "cwd", return_value=work):
                for name in ("paths", "bundle"):
                    exec(cells[name], state)
            code = state["code"]
            # Compare contents, since zlib versions may compress the same source differently.
            with zipfile.ZipFile(io.BytesIO(payload())) as expected:
                self.assertEqual(
                    {p.relative_to(code).as_posix() for p in code.rglob("*") if p.is_file()},
                    set(expected.namelist()),
                )
                for name in expected.namelist():
                    self.assertEqual(
                        (code / name).read_bytes(),
                        expected.read(name),
                        "Regenerate with python scripts/final_notebook.py",
                    )
            self.assertEqual(state["output"], volume / "runs" / "pair_from_csv")
            self.assertEqual(state["data"], work)
            subprocess.run(["bash", "-n", "scripts/run_pair.sh"], cwd=code, check=True)
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join(
                str(Path(p).resolve())
                for p in sys.path
                if p and Path(p).resolve() != NOTEBOOK.parents[1]
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from avito_price import from_csv, pair_qa, pair_pool, pair_llm, decoder_backend; "
                    "assert from_csv.config()['shots']==['zero']",
                ],
                cwd=code,
                env=env,
                check=True,
            )
            with patch("subprocess.Popen") as popen:
                child = popen.return_value.__enter__.return_value
                child.wait.return_value = 0
                exec(cells["run"], state)
                self.assertEqual(popen.call_args.kwargs["cwd"], code)
                self.assertEqual(
                    popen.call_args.args[0][-4:],
                    ["--data", str(work), "--output", str(state["output"])],
                )
            compile(cells["results"], "results", "exec")

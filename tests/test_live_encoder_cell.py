import json
import unittest
from pathlib import Path
from unittest.mock import Mock


class EncoderCell(unittest.TestCase):
    def test_notebook_routes_both_splits(self):
        repo = Path(__file__).resolve().parents[1]
        cells = json.loads((repo / "notebooks/live_a100.ipynb").read_text())["cells"]
        cell = "".join(cells[5]["source"])
        self.assertEqual(cell.strip(), (repo / "scripts/live_encoder_cell.py").read_text().strip())
        runner = Mock()
        runner.setup.return_value = {}
        scope = dict(
            runner=runner,
            root="root",
            volume="volume",
            lock=object(),
            weights="weights",
            python="python",
            env={},
            logged=Mock(),
        )
        exec(cell, scope)
        callback = runner.run.call_args.args[-1]
        for split in ("val", "test"):
            for phase in ("qa", "pool", "qwen", "tlite", "finish"):
                args = ["root", "weights", split, phase]
                cmd = ["python", "-u", "-m", "avito_price.live", *args]
                tag = split + "_" + phase
                callback(cmd, tag)
                if phase in ("qa", "pool"):
                    call = runner.process.call_args.args
                    self.assertEqual(call[4], ["-u", "launch.py", *args])
                    self.assertEqual(call[1]["HF_HUB_OFFLINE"], "0")
                else:
                    scope["logged"].assert_called_with(cmd, tag)
        self.assertEqual(runner.process.call_count, 4)
        self.assertEqual(scope["logged"].call_count, 6)

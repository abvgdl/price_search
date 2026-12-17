import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from avito_price import from_csv as pipeline
from avito_price.pair_io import read, save


def sample(data, split):
    with (data / f"{split}.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["chat_id", "vertical", "payload"] + ([] if split == "test" else ["target"])
        )
        for i in range(48):
            offer = i % 2 == 0
            text = ("куплю за 500" if offer else "доставка за 500?") + f" {split} пример{i}"
            payload = json.dumps([dict(side=False, text=text)])
            writer.writerow(
                [str(i), pipeline.VERTICALS[i // 12], payload]
                + ([] if split == "test" else ["500" if offer else "NONE"])
            )


class FromCSVTest(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            root = data / "run"
            sample(data, "train")
            sample(data, "val")
            phases = []

            def launch(cmd, check):
                phase = cmd[cmd.index("--worker") + 1]
                phases.append(phase)
                pipeline.worker(root, data, phase)
                if phase == "val_fit":
                    self.assertTrue((root / "selection.json").exists())
                    sample(data, "test")
                if phase.endswith(("qwen", "tlite")):
                    self.assertEqual(cmd[0], "decoder")

            def score(root, folder, name, cfg, train, ds, pool):
                self.assertTrue(all(d.target is None for d in ds))
                save(
                    folder / f"{name}_zero.json",
                    [
                        dict(
                            id=r["id"],
                            options=r["opts"],
                            p=[1 / len(r["opts"])] * len(r["opts"]),
                            logits=[[0] * len(r["opts"])],
                        )
                        for r in pool
                    ],
                )

            with (
                patch("avito_price.pair_qa.qa", return_value=[[]] * 48),
                patch(
                    "avito_price.pair_pool.e5",
                    side_effect=lambda r, d, g, c: [[0.5] * len(cs) for cs in g],
                ),
                patch("avito_price.pair_llm.score", side_effect=score),
                patch.object(pipeline, "fit_e5"),
                patch.object(pipeline.subprocess, "run", side_effect=launch),
            ):
                pipeline.run(root, data, "decoder")
                pipeline.run(root, data, "decoder")
                self.assertEqual(phases, pipeline.PHASES)
                self.assertEqual(read(root / "metrics.json")["rows"], 48)
                (data / "train.csv").write_text("changed")
                with self.assertRaises(ValueError):
                    pipeline.run(root, data, "decoder")

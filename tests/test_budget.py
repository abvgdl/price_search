import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from avito_price.budget import pack, partition
from avito_price.budget_eval import apply_rule, evaluate, tune
from avito_price.data import NONE, VERTICALS, Dialogue, Message
from avito_price.pair_io import read
from scripts.budget_runner import process


def dialogues(n):
    return [
        Dialogue(
            i,
            str(i),
            VERTICALS[i % 4],
            (Message(True, str(i)), Message(False, "500;600")),
            "500" if i % 8 < 4 else NONE,
        )
        for i in range(n)
    ]


class BudgetTests(unittest.TestCase):
    def test_isolation(self):
        ds = dialogues(500)
        split = partition(ds + [ds[0]], ds[1:3])
        self.assertEqual(split["excluded"], [1, 2])
        self.assertEqual(
            sorted(split["fit"] + split["dev"]),
            sorted(sum((split[k] for k in ("O0", "O1", "O2")), [])),
        )
        self.assertEqual(
            sorted(sum((split[k] for k in ("fit", "dev", "meta", "cal", "excluded")), [])),
            list(range(501)),
        )
        for ids in split.values():
            self.assertEqual(0 in ids, 500 in ids)

    def test_literal_candidates(self):
        ds = dialogues(1)
        item = dict(message_index=1, start=4, end=7, text="600", score=2.0)
        rows, groups = pack(ds, dict(Q1=[[item]]), "Q1")
        self.assertEqual([x.text for x in groups[0]], ["600", "500"])
        self.assertTrue(rows[0][0]["regex"] and rows[0][0]["qa"])
        with self.assertRaises(ValueError):
            pack(ds, dict(Q1=[[dict(item, message_index=0)]]), "Q1")

    def test_tied_confidences(self):
        ds = dialogues(8)
        valid = np.ones(8, dtype=bool)
        cut, quality = tune(ds, np.arange(8) < 4, valid, np.ones(8) * 0.6, list(range(8)))
        self.assertAlmostEqual(quality, 2 / 3)
        self.assertEqual(cut, 0.6)

    def test_frozen_policy(self):
        ds = dialogues(160)
        vals = [0.8 if d.target != NONE else 0.1 for d in ds]
        rows = [
            [dict(text="500", qa=True, regex=True), dict(text="600", qa=False, regex=True)]
            for d in ds
        ]
        scores = dict(
            Q1=[[p, 0.01] for p in vals],
            R1=[[0.2, 0.3]] * 160,
            V1=[[p, 0.2] for p in vals],
            L1=[[1 - p, p, 0.0] for p in vals],
            P1=vals,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evaluate(
                root,
                ds,
                rows,
                scores,
                list(range(112)),
                list(range(112, 136)),
                list(range(136, 160)),
                time.time() + 300,
            )
            rules = read(root / "rules.json")
            pred = read(root / "predictions.json")["answers"]
            self.assertIn("L1+P1", rules)
            self.assertIn("R1_first_V1", rules)
            self.assertIn("logreg", rules)
            for name, rule in rules.items():
                test_scores = {k: v[136:] for k, v in scores.items()}
                got = apply_rule(root, ds[136:], rows[136:], test_scores, rule)
                self.assertEqual(got, pred[name])

    def test_watchdog(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "logs").mkdir()
            with (root / "lock").open("a") as lock:
                with self.assertRaises(TimeoutError):
                    process(
                        root,
                        dict(os.environ),
                        lock,
                        "sleep",
                        ["-c", "import time; time.sleep(20)"],
                        time.time() + 0.3,
                    )

    def test_expired_budget_cannot_restart_training(self):
        from scripts.budget_runner import run, write

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "elapsed.json", dict(seconds=8 * 3600))
            with self.assertRaises(TimeoutError):
                run(root, root, None, time.time())

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from avito_price.data import Dialogue, Message
from avito_price.pair_io import batches
from avito_price.pair_llm import tokenize
from avito_price.pair_mix import dist
from avito_price.pair_qa import decode, windows


class TestPair(unittest.TestCase):
    def test_offsets(self):
        class Enc(dict):
            def sequence_ids(self, k):
                return [None, 1, 1, 1, 1]

        d = Dialogue(
            0,
            "1",
            "Goods",
            (Message(True, "500"), Message(False, "500 500"), Message(False, "500")),
            "500",
        )

        def tokenizer(q, text, **kwargs):
            import re

            return Enc(
                input_ids=[[0, 10, 10, 10, 10]],
                offset_mapping=[[(0, 0)] + [m.span() for m in re.finditer("500", text)]],
            )

        cfg = dict(question="?", tokens=8, length=64, stride=8, top=5)
        rows, label = windows(d, tokenizer, cfg)
        self.assertEqual(label, "aligned")
        self.assertEqual(rows[0][2], [(2, 2), (3, 3), (4, 4)])
        pred = decode(d, rows, [([0, 99, 1, 2, 3], [0, 99, 1, 2, 3])], cfg)
        self.assertEqual(sum(r["text"] == "500" for r in pred), 3)
        self.assertTrue(all(r["message_index"] > 0 and len(r["text"]) <= 7 for r in pred))

    def test_token_boundary(self):
        tok = Mock()
        tok.apply_chat_template.return_value = "prompt"
        tok.encode.side_effect = lambda t, **kw: [ord(x) for x in t]
        self.assertEqual(tokenize(tok, [], 3)[1], [65, 66, 67])
        tok.encode.side_effect = lambda t, **kw: [1, 2]
        with self.assertRaises(ValueError):
            tokenize(tok, [], 3)

    def test_completed_batches(self):
        import torch

        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "scores.db"
            tasks = [(str(x), x, x) for x in range(5)]

            def infer(rows):
                if len(rows) > 2:
                    raise torch.cuda.OutOfMemoryError()
                if 0 in rows:
                    raise InterruptedError()
                return rows

            with self.assertRaises(InterruptedError):
                batches(db, "a", tasks, 4, infer)
            cb = Mock(side_effect=lambda x: x)
            self.assertEqual(batches(db, "a", tasks, 4, cb), list(range(5)))
            cb.assert_called_once_with([0])

    def test_pooling(self):
        a, b = np.array([[0.2, 0.8, 0]]), np.array([[0.6, 0.4, 0]])
        for method in ("A0", "A1", "A2", "A3"):
            p = dist([a, b], [0.5, 0.5], method)
            self.assertAlmostEqual(p.sum(), 1)
            self.assertEqual(p[0, 2], 0)

    def test_single_decoder_submission(self):
        from avito_price.pair import compare
        from avito_price.pair_io import save

        folder = None
        cfg = dict(
            threshold=0.105,
            qwen=dict(enabled=True),
            tlite=dict(enabled=True),
            shots=["zero"],
            variant="fast",
            refit_cat=False,
            qa=dict(enabled=False),
            cat=True,
            e5=True,
            presence=True,
        )
        row = dict(
            id="1",
            v="Goods",
            p=0.9,
            opts=["NONE", "50"],
            target=None,
            rawcat=["50"],
            cat=["50"],
            pool=[dict(text="50", e5_score=0.8, catboost_score=0.9)],
            regex=["50"],
            emit=True,
            gate=0.6,
            cloud=None,
        )
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            save(
                folder / "qwen_zero.json",
                [dict(id="1", options=row["opts"], p=[0.1, 0.9], logits=[[0, 1]])],
            )
            self.assertEqual(compare(folder, cfg, [], [], [row], "qwen_zero"), ["50"])

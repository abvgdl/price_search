import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from avito_price import compact as c
from avito_price.data import NONE, Dialogue, Message


class CompactTest(unittest.TestCase):
    def test_choice(self):
        rows = [[], [dict(text="500"), dict(text="500 ₽")]]
        self.assertEqual(c.answers(rows, [[], [0.1, 0.2, 0.7]]), [NONE, "500 ₽"])
        with self.assertRaises(ValueError):
            c.answers(rows, [[], [0.1, 0.9]])

    def test_finetune(self):
        import torch
        from transformers import BertConfig, BertModel, BertTokenizerFast

        from avito_price.stage5_model import END, MARKERS, ROLES, START, ListModel

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            vocab = root / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n500\n600\n")
            tok = BertTokenizerFast(vocab_file=str(vocab))
            tok.add_special_tokens(
                dict(additional_special_tokens=[*MARKERS, *ROLES.values(), START, END])
            )

            def restore(*args):
                torch.manual_seed(1)
                net = ListModel(
                    BertModel(
                        BertConfig(
                            vocab_size=len(tok),
                            hidden_size=8,
                            num_attention_heads=2,
                            num_hidden_layers=1,
                            intermediate_size=12,
                        )
                    )
                )
                return dict(kind="list", k=8, length=128), tok, net

            ds = [
                Dialogue(
                    i, str(i), "Goods", (Message(False, "500, 600"),), "500" if i % 2 else NONE
                )
                for i in range(10)
            ]
            rows = c.union(ds, [[] for _ in ds])
            for g in rows:
                for r in g:
                    r["r3"] = 0.8
            with patch.object(c, "restore", restore), patch.object(c, "EPOCHS", 1):
                for mode in c.MODES:
                    c.train(root, None, ds, rows, 6, mode, "cpu")
                    c.train(root, None, ds, rows, 10, mode, "cpu", epochs=1)
                preds = c.evaluate(root, None, "val", ds, rows, ("base", *c.MODES), "cpu")
                self.assertEqual(len(preds["features"]), 10)

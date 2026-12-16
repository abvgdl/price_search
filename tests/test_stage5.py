import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from avito_price.candidates import generate
from avito_price.data import NONE, Dialogue, Message
from avito_price.stage5_eval import best, tune


class DecisionTest(unittest.TestCase):
    def test_skip_and_rescue(self):
        row = {"options": [{"text": "500", "e": 0.91}, {"text": "700", "e": 0.75}]}
        self.assertEqual(best(row, [0.1, 0.9], dict(k=3, kind="blend25"))[0], "700")
        self.assertEqual(best({"options": []}, [], dict(k=1, kind="validator")), (NONE, -1.0))

    def test_calibration_only(self):
        ds = [Dialogue(i, str(i), "Goods", (), t) for i, t in enumerate(["500", NONE, NONE])]
        ranks = {0: ("500", 0.8), 1: ("700", 0.35), 2: ("300", 0.99)}
        t, q = tune(ds, [0, 1], ranks)
        self.assertEqual(t, 0.36)
        self.assertEqual(q, 0.25)


class ResumeTest(unittest.TestCase):
    def test_restore_and_predict(self):
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

        from avito_price import stage5_model as m
        from avito_price import stage5_train as tr

        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n500\n600\n")
            t = BertTokenizerFast(vocab_file=str(path / "vocab.txt"))
            t.save_pretrained(path)
            BertForSequenceClassification(
                BertConfig(
                    vocab_size=len(t),
                    hidden_size=8,
                    num_attention_heads=2,
                    num_hidden_layers=1,
                    intermediate_size=12,
                )
            ).save_pretrained(path)
            ds = [
                Dialogue(
                    i,
                    str(i),
                    "Goods",
                    (Message(False, "500, 600"), Message(True, "500")),
                    "500" if i % 2 else NONE,
                )
                for i in range(10)
            ]
            gs = generate(ds, "extended")
            rows = [dict(options=[dict(text=c.text, index=j) for j, c in enumerate(g)]) for g in gs]
            with patch.dict(m.MODELS, small=(d, None)):
                for kind in ("binary", "list"):
                    spec = dict(
                        name=kind, kind=kind, k=8, size="small", epochs=2, lr=2e-5, length=128
                    )

                    def run():
                        return tr.train(
                            path,
                            spec,
                            ds,
                            rows,
                            gs,
                            [0, 1, 2, 3],
                            [4, 5],
                            [6, 7],
                            dict(seed=42, batch=2, patience=2),
                            "cpu",
                        )

                    ck = tr.Store.checkpoint

                    def interrupt(*args):
                        ck(*args)
                        raise InterruptedError()

                    with (
                        patch.object(tr.Store, "checkpoint", interrupt),
                        self.assertRaises(InterruptedError),
                    ):
                        run()
                    result = run()
                    self.assertEqual(len(result["history"]), 2)
                    self.assertEqual(run(), result)
                    self.assertEqual(
                        len(result["probabilities"]["6"]), len(gs[6]) + int(kind == "list")
                    )

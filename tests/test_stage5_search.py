import unittest
from types import SimpleNamespace

import torch

from avito_price.data import NONE, Dialogue, Message
from avito_price.pair_qa import decode as qa_decode
from avito_price.search_eval import VARIANTS, evaluate, pools, rank
from avito_price.search_ner import decode, labels, loss


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.d = Dialogue(
            0,
            "1",
            "Services",
            (Message(True, "500"), Message(False, "12,5к"), Message(False, "12,5к")),
            "12,5к",
        )
        self.row = (
            [0] * 6,
            {2: (1, 0, 4, 0, 4), 3: (1, 4, 5, 4, 5), 4: (2, 0, 5, 6, 11)},
            [(2, 3), (4, 4)],
        )

    def test_bio(self):
        self.assertEqual(labels(self.row), [-100, -100, 1, 2, 1, -100])
        logits = [[0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 0, 4], [0, 0, 1], [0, 1, 0]]
        hits = decode(self.d, [self.row] * 2, [logits] * 2, dict(tokens=5, top=5))
        self.assertEqual([(h["text"], h["message_index"]) for h in hits], [("12,5к", 1)])
        out = SimpleNamespace(logits=torch.ones(1, 6, 3, requires_grad=True))
        self.assertEqual(loss(out, [([0] * 6, {}, [(0, 0)])]).item(), 0)
        loss(out, [self.row]).backward()
        self.assertEqual(out.logits.grad[0, 1].abs().sum(), 0)

    def test_qa(self):
        hits = qa_decode(
            self.d, [self.row], [([0, 8, 7, 0, 0, 0], [0, 8, 0, 6, 7, 0])], dict(tokens=5, top=1)
        )
        self.assertTrue(all(h["text"] == "12,5к" for h in hits))
        self.assertEqual(len(hits), 2)

    def test_independent_sources(self):
        span = dict(message_index=2, start=0, end=4, text="12,5")
        g = pools([self.d], dict(qa=[[span]], ner=[[]]))[0]
        es = [float(i) for i in range(len(g))]
        orders = {k: rank(g, es, v) for k, v in VARIANTS.items()}
        self.assertEqual(orders["G2"], [])
        self.assertEqual([x["text"] for x in orders["G1"]], ["12,5"])
        self.assertEqual(orders["G4"], orders["G0"])
        self.assertEqual(orders["G3"], orders["G5"])
        self.assertEqual(g[orders["G1"][0]["index"]][0].message_index, 2)
        with self.assertRaises(ValueError):
            pools([self.d], dict(qa=[[dict(message_index=0, start=0, end=3, text="500")]]))

    def test_new_and_rejected(self):
        missing = dict(order=[], answer=NONE)
        found = dict(order=[dict(text=self.d.target)], answer=NONE)
        emitted = dict(found, answer=self.d.target)
        result = evaluate([self.d] * 2, {"G0": [missing] * 2, "G1": [found, emitted]}, [NONE] * 2)
        m = result["G1"]["search"]["Services"]
        self.assertEqual((m["new"], m["new_first"], m["new_emitted"], m["fixed"]), (2, 2, 1, 1))
        self.assertEqual(m["rejected_correct"], 1)

    def test_archived_probability_matches_only_original_occurrence(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from avito_price.pair_io import save
        from avito_price.search_score import frozen_scores

        d = Dialogue(0, "1", "Services", (Message(False, "x500"), Message(False, "500")), "500")
        groups = pools([d], {"ner": [[dict(message_index=0, start=1, end=4, text="500")]]})
        with TemporaryDirectory() as tmp:
            inp = Path(tmp)
            save(inp / "ranked.json", [dict(fold=-1, id="1", options=[dict(text="500", b=0.35)])])
            self.assertEqual(frozen_scores(inp, [d], groups), {("1", 1): 0.35})

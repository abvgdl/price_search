import unittest

from avito_price.data import NONE, Dialogue
from avito_price.live import shortlist
from avito_price.pair_llm import question


class Live(unittest.TestCase):
    def test_promote_outside_e5_shortlist(self):
        row = dict(pool=[dict(text=str(i)) for i in range(10)])
        shortlist([row], [[i / 10 for i in range(10)]])
        self.assertEqual(row["opts"], [NONE, "9", "8", "7", "6", "5", "4", "3", "2"])
        text = question(Dialogue(0, "0", "Goods", (), None), row["opts"])
        self.assertIn("A — NONE\nB — 9\nC — 8", text)

    def test_incomplete_scores(self):
        with self.assertRaises(ValueError):
            shortlist([dict(pool=[dict(text="10")])], [[]])

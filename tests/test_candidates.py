import tempfile
import unittest
from pathlib import Path

from avito_price.candidates import extract_candidates, load_candidates, save_candidates
from avito_price.data import Dialogue, Message


class CandidateTest(unittest.TestCase):
    def test_range_inherits_scale_and_keeps_exact_upper_endpoint(self):
        dialogue = Dialogue(0, "1", "Goods", (Message(False, "100 тысяч — 150"),), "150")
        candidates = {item.text: item.value for item in extract_candidates(dialogue, "numeric")}
        self.assertEqual(candidates["150"], 150000)
        self.assertEqual(candidates["100 тысяч — 150"], 150000)

    def test_exact_buyer_spans_and_normalization(self):
        buyer = "12 000, 12,5к, 13 тысяч, 500 ₽ и 60-80 к; шесть сотен; лям; <PERSON_NAME-#7>"
        dialogue = Dialogue(
            0, "0001", "Goods", (Message(True, "999999"), Message(False, buyer)), "NONE"
        )
        numeric = extract_candidates(dialogue, "numeric")
        extended = extract_candidates(dialogue, "extended")
        values = {candidate.text: candidate.value for candidate in extended}
        for text, value in {
            "12 000": 12000,
            "12,5к": 12500,
            "13 тысяч": 13000,
            "500 ₽": 500,
            "80 к": 80000,
            "60-80 к": 80000,
            "шесть сотен": 600,
            "лям": 1000000,
        }.items():
            self.assertEqual(values[text], value)
        self.assertTrue(set(numeric) <= set(extended))
        self.assertNotIn("7", values)
        self.assertNotIn("999999", values)
        self.assertTrue(all(buyer[c.start : c.end] == c.text for c in extended))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.csv"
            save_candidates(path, [extended])
            self.assertEqual(load_candidates(path, [dialogue]), [extended])

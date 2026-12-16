import csv
import json
import tempfile
import unittest
from pathlib import Path

from avito_price.data import Dialogue, Message, load_dialogues, write_csv, write_submission
from avito_price.metrics import exact_macro_f1


class DataTest(unittest.TestCase):
    def test_submission_preserves_id_and_exact_text(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "test.csv"
            answer = Path(folder) / "answer.csv"
            payload = json.dumps([{"side": False, "text": "За 12,5к?"}])
            write_csv(source, ("chat_id", "vertical", "payload"), [("0007", "Goods", payload)])
            dialogues = load_dialogues(source, labelled=False)
            write_submission(answer, dialogues, ["12,5к"])
            with answer.open(newline="", encoding="utf-8") as stream:
                self.assertEqual(
                    list(csv.reader(stream)), [["chat_id", "target_price"], ["0007", "12,5к"]]
                )
            with self.assertRaises(ValueError):
                write_submission(answer, dialogues, ["12500"])

    def test_f1_is_exact_and_ignores_correct_none(self):
        dialogues = [
            Dialogue(0, "1", "Goods", (Message(False, "12 000"),), "12 000"),
            Dialogue(1, "1", "Goods", (), "NONE"),
            Dialogue(2, "2", "Transport", (), "200"),
        ]
        result = exact_macro_f1(dialogues, ["12 000", "NONE", "200₽"])
        self.assertEqual(result["by_vertical"]["Goods"]["f1"], 1.0)
        self.assertEqual(result["by_vertical"]["Transport"]["f1"], 0.0)
        self.assertEqual(result["macro_f1"], 0.25)

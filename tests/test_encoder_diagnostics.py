import unittest

from avito_price.candidates import generate
from avito_price.data import NONE, Dialogue, Message
from avito_price.encoder_diagnostics import diagnose_split


class EncoderDiagnosticsTest(unittest.TestCase):
    def test_separates_search_ranking_and_emission_errors(self):
        dialogues = [
            Dialogue(0, "1", "Services", (Message(False, "100 и 200"),), "200"),
            Dialogue(1, "2", "Services", (Message(False, "300"),), "300"),
            Dialogue(2, "3", "Services", (Message(False, "400"),), NONE),
            Dialogue(3, "4", "Services", (Message(False, "500"),), "550"),
        ]
        groups = generate(dialogues, "extended")
        scores = []
        for dialogue, group, probability in zip(dialogues, groups, (0.9, 0.1, 0.9, 0.1)):
            top = group[0]
            scores.append(
                {
                    "row_id": dialogue.row_id,
                    "chat_id": dialogue.chat_id,
                    "vertical": dialogue.vertical,
                    "target": dialogue.target,
                    "top_candidate": top.text,
                    "catboost_score": "0.8",
                    "candidate_message": str(top.message_index),
                    "candidate_start": str(top.start),
                    "candidate_end": str(top.end),
                    "dialogue_probability": str(probability),
                    "dialogue_presence": top.text if probability > 0.5 else NONE,
                }
            )
        result, _ = diagnose_split(dialogues, groups, scores, 0.2)
        services = result["diagnostic"]["Services"]
        self.assertEqual(services["search_misses"], 1)
        self.assertEqual(services["ranking_misses"], 1)
        self.assertEqual(services["rejected_correct_top"], 1)
        self.assertEqual(services["false_prices"], 1)
        self.assertEqual(services["emission_errors"], 2)

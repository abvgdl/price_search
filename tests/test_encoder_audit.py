import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from avito_price.candidates import extract_candidates
from avito_price.data import NONE, Dialogue, Message
from avito_price.encoder_audit import compare_decisions


class EncoderDecisionAuditTest(unittest.TestCase):
    def test_disentangles_rank_and_threshold_changes(self):
        def case(i, target, old, new):
            messages = (Message(True, "Цена 1200 руб."), Message(False, "1200 или за 1000?"))
            dialogue = Dialogue(i, str(i), "Services", messages, target)
            candidates = {c.text: asdict(c) for c in extract_candidates(dialogue, "extended")}

            def ranking(top):
                text, score = top
                return [dict(candidates[text], score=score)] + [
                    dict(candidate, score=0.01)
                    for other, candidate in candidates.items()
                    if other != text
                ]

            row = {
                key: getattr(dialogue, key) for key in ("row_id", "chat_id", "vertical", "target")
            }
            row.update(
                dialogue_probability=0.5,
                catboost_ranking=ranking(old),
                encoder_ranking=ranking(new),
                predictions={},
            )
            return dialogue, row

        dialogues, rankings = zip(
            *(
                case(0, "1000", ("1000", 0.8), ("1000", 0.4)),
                case(1, "1000", ("1000", 0.8), ("1200", 0.8)),
                case(2, NONE, ("1000", 0.3), ("1200", 0.8)),
                case(3, NONE, ("1200", 0.8), ("1000", 0.3)),
                case(4, "1000", ("1200", 0.8), ("1000", 0.8)),
                case(5, "1000", ("1000", 0.8), ("1000", 0.55)),
            )
        )
        thresholds = {"baseline_original": 0.2, "catboost": 0.25, "encoder": 0.3}
        with TemporaryDirectory() as path:
            audit = Path(path) / "audit.jsonl"
            report = compare_decisions(dialogues, rankings, thresholds, audit)
            transitions = report["encoder_vs_recalibrated_catboost"]["Services"]
            self.assertEqual(transitions["top_broken"], 1)
            self.assertEqual(transitions["top_corrected"], 1)
            self.assertEqual(transitions["exact_to_none_same_exact_top"], 2)
            self.assertEqual(transitions["new_false_prices"], 1)
            self.assertEqual(transitions["removed_false_prices"], 1)
            self.assertEqual(report["counts"]["encoder"]["Services"]["exact_top_to_none"], 2)
            self.assertEqual(
                report["counts"]["encoder_at_catboost_cutoff"]["Services"]["exact_top_to_none"], 1
            )
            self.assertIn("ranking_signals", json.loads(audit.read_text().splitlines()[1]))
            rankings[0]["encoder_ranking"].pop()
            with self.assertRaisesRegex(ValueError, "different candidates"):
                compare_decisions(dialogues, rankings, thresholds, audit)

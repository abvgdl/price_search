import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from avito_price.candidates import extract_candidates
from avito_price.data import NONE, Dialogue, Message
from avito_price.encoder_ranker import (
    END,
    ROLES,
    START,
    competitive_examples,
    encode_dialogue_candidates,
)
from avito_price.encoder_reranking import archive_checkpoint, ranking_changes, run


class TestTokenizer:
    cls_token_id, sep_token_id = 1, 2

    def __init__(self):
        self.vocab = {token: i for i, token in enumerate((*ROLES.values(), START, END), start=3)}

    def encode(self, text, **kwargs):
        return [self.vocab.setdefault(token, len(self.vocab) + 10) for token in text.split()]

    def convert_tokens_to_ids(self, tokens):
        return self.vocab[tokens] if isinstance(tokens, str) else [self.vocab[t] for t in tokens]


class EncoderRankerTest(unittest.TestCase):
    def test_long_dialogue_keeps_candidate_and_markers(self):
        message = "префикс " * 200 + "12,5к " + "хвост " * 200
        dialogue = Dialogue(
            0, "1", "Goods", (Message(True, "сколько"), Message(False, message)), "12,5к"
        )
        candidates = [
            candidate
            for candidate in extract_candidates(dialogue, "extended")
            if candidate.text == "12,5к"
        ]
        tokenizer = TestTokenizer()
        (sequence,) = encode_dialogue_candidates(dialogue, candidates, tokenizer, 24)
        lo = sequence.index(tokenizer.vocab[START])
        hi = sequence.index(tokenizer.vocab[END])
        self.assertEqual(lo + 2, hi)
        self.assertEqual(sequence[lo + 1], tokenizer.vocab["12,5к"])
        self.assertEqual(sequence[lo - 1], tokenizer.vocab[ROLES[False]])
        self.assertEqual(len(sequence), 24)

    def test_competing_candidates_share_a_dialogue(self):
        messages = (Message(False, "Не за 1200, а за 1000"),)
        positive = Dialogue(0, "1", "Services", messages, "1000")
        negative = Dialogue(1, "2", "Services", messages, NONE)
        groups = [extract_candidates(row, "extended") for row in (positive, negative)]
        ((dialogue, candidates, labels),) = competitive_examples((positive, negative), groups)
        self.assertEqual(dialogue, positive)
        self.assertEqual(dict(zip([c.text for c in candidates], labels)), {"1200": 0, "1000": 1})

    def test_ranking_comparison_counts_corrections_and_regressions(self):
        dialogues = [
            Dialogue(i, str(i), "Services", (Message(False, "1200 и 1000"),), "1000")
            for i in range(2)
        ]
        groups = [extract_candidates(row, "extended") for row in dialogues]
        old = [("1200", 0.9), ("1000", 0.8)]
        new = [("1000", 0.9), ("1200", 0.8)]
        self.assertEqual(
            ranking_changes(dialogues, groups, old, new)["Services"],
            {
                "covered": 2,
                "baseline_top_exact": 1,
                "encoder_top_exact": 1,
                "top_corrected": 1,
                "top_broken": 1,
            },
        )

    def test_archive_carries_weights_tokenizer_and_decision_metadata(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            model = output / "checkpoint"
            model.mkdir()
            weights = b"test checkpoint bytes"
            (model / "model.safetensors").write_bytes(weights)
            (model / "tokenizer.json").write_text("{}", encoding="utf8")
            names = ("config.json", "thresholds.json", "metrics.json")
            for name in names:
                (output / name).write_text("{}", encoding="utf8")
            with ZipFile(archive_checkpoint(output)) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {
                        *names,
                        "checkpoint/model.safetensors",
                        "checkpoint/tokenizer.json",
                    },
                )
                self.assertEqual(archive.read("checkpoint/model.safetensors"), weights)

    def test_pytorch_backend_is_selected_before_loading_transformers(self):
        def verify_backend(_config):
            self.assertEqual(os.environ["USE_TF"], "0")
            self.assertEqual(os.environ["USE_TORCH"], "1")

        with (
            patch.dict(os.environ, {"USE_TF": "1", "USE_TORCH": "0"}),
            patch(
                "avito_price.encoder_reranking.run_evaluation",
                side_effect=verify_backend,
            ),
        ):
            run({"phase": "evaluate"})

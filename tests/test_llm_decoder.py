import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from avito_price.data import NONE, Dialogue, Message
from avito_price.decoder_backend import decoder_source
from avito_price.decoder_data import choose_k, read_jsonl, record, resume_response_cache
from avito_price.decoder_metrics import cascade_answers, compare
from avito_price.decoder_prompt import build_prompt, parse_response
from avito_price.llm_decoder import decode_mode


class DecoderExperimentTest(unittest.TestCase):
    def setUp(self):
        self.dialogue = Dialogue(
            0,
            "chat",
            "Services",
            (
                Message(True, "Предложите цену"),
                Message(False, "500 дорого, могу 300"),
            ),
            "300",
        )
        start = self.dialogue.messages[1].text.index("300")
        self.choices = [
            {"message_index": 1, "start": 0, "end": 3, "text": "500", "score": 0.6},
            {"message_index": 1, "start": start, "end": start + 3, "text": "300", "score": 0.55},
        ]

    def test_strict_ids_and_evidence(self):
        self.assertEqual(parse_response(" ID: 2 ", "direct_id", 2, 2), 2)
        self.assertIsNone(parse_response("ID: 0", "direct_id", 2, 2))
        self.assertIsNone(parse_response("ID: 3", "direct_id", 2, 2))
        self.assertIsNone(parse_response("ID: 2, цена 300", "direct_id", 2, 2))
        self.assertIsNone(parse_response("ID: 2", "evidence_then_id", 2, 2))
        self.assertIsNone(
            parse_response("ОПОРА: 3 | РОЛЬ: предложение\nID: 2", "evidence_then_id", 2, 2)
        )
        self.assertEqual(
            parse_response("ОПОРА: 2 | РОЛЬ: предложение\nID: 2", "evidence_then_id", 2, 2), 2
        )

    def test_prompt_uses_one_based_roles_and_fixed_candidates(self):
        direct = build_prompt(self.dialogue, self.choices, [], "direct_id")
        evidence = build_prompt(self.dialogue, self.choices, [], "evidence_then_id")
        self.assertEqual(direct[-1], evidence[-1])
        self.assertIn('2. BUYER "500 дорого, могу 300"', direct[-1]["content"])
        self.assertIn('2. Реплика 2, фрагмент "300"', direct[-1]["content"])

    def test_complete_record_without_final_newline(self):
        with TemporaryDirectory() as output:
            path = Path(output) / "responses.jsonl"
            item = {"row_id": 0, "response": "первая\u2028вторая\u0085третья"}
            raw = json.dumps(item, ensure_ascii=False).encode("utf-8")
            path.write_bytes(raw)
            self.assertEqual(read_jsonl(path), [item])
            with path.open("a+b") as stream:
                self.assertEqual(resume_response_cache(stream), [item])
            self.assertEqual(path.read_bytes(), raw + b"\n")

    def test_corrupt_terminated_record_is_preserved(self):
        with TemporaryDirectory() as output:
            path = Path(output) / "responses.jsonl"
            raw = b'{"row_id": 0}\n{"row_id": 1,\n{"row_id": 2}\n'
            path.write_bytes(raw)
            with path.open("a+b") as stream:
                with self.assertRaisesRegex(ValueError, "line 2"):
                    resume_response_cache(stream)
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(list(path.parent.glob("*.incomplete-*")), [])

    def test_persistent_decoder_snapshot_downloads_missing_shards_once(self):
        model, revision = "test/decoder", "pinned-revision"
        with (
            TemporaryDirectory() as output,
            patch.dict(os.environ, {"AVITO_DECODER_HUB_CACHE": output}),
        ):
            cache = Path(output).resolve()
            snapshot = cache / "models--test--decoder" / "snapshots" / revision
            snapshot.mkdir(parents=True)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
                (snapshot / name).write_text("{}", encoding="utf-8")
            index = {"weight_map": {"parameter": "model-00001-of-00001.safetensors"}}
            (snapshot / "model.safetensors.index.json").write_text(
                json.dumps(index), encoding="utf-8"
            )
            shard = snapshot / "model-00001-of-00001.safetensors"

            def finish_download(**_):
                shard.write_bytes(b"shard")
                return str(snapshot)

            download = Mock(side_effect=finish_download)
            with patch.dict(
                "sys.modules", {"huggingface_hub": SimpleNamespace(snapshot_download=download)}
            ):
                self.assertEqual(
                    decoder_source(model, revision), (str(snapshot), {"local_files_only": True})
                )
                self.assertEqual(
                    decoder_source(model, revision), (str(snapshot), {"local_files_only": True})
                )
                download.assert_called_once()
                self.assertEqual(download.call_args.kwargs["cache_dir"], cache)
                self.assertEqual(download.call_args.kwargs["revision"], revision)

    def test_fallback_frozen_none_coverage_and_cascade(self):
        valid = record(self.dialogue, self.choices, True, 0.5)
        no_price = Dialogue(1, "other", "Services", self.dialogue.messages, "300")
        rows = [valid, record(no_price, self.choices, False, 0.02)]
        self.assertEqual(choose_k(rows, 1, 0.005)[0], 2)

        class FakeDecoder:
            settings = {"name": "fixture"}

            def __init__(self):
                self.calls = 0

            def generate(self, _prompt):
                self.calls += 1
                return {"response": "2\u2028", "status": "generated"}

            def memory(self):
                return {}

        mock = FakeDecoder()
        with TemporaryDirectory() as output:
            lock = {"k": 2, "rows_sha256": "fixture"}
            args = (mock, [self.dialogue, no_price], rows, [], lock, "direct_id", Path(output))
            answers = decode_mode(*args)
            cache = Path(output) / "responses.jsonl"
            first_record, _ = cache.read_bytes().split(b"\n", 1)
            truncated = b'{"row_id": 1, "response": "\xd0'
            cache.write_bytes(first_record + b"\n" + truncated)
            self.assertEqual(decode_mode(*args), answers)
            self.assertEqual(mock.calls, 1)
            self.assertEqual(read_jsonl(cache), answers)
            backups = list(cache.parent.glob("responses.jsonl.incomplete-*"))
            self.assertEqual([backup.read_bytes() for backup in backups], [truncated])
            self.assertEqual([item["prediction"] for item in answers], ["300", NONE])
            report = compare([self.dialogue, no_price], rows, answers, 2, replicates=32)
            self.assertEqual(report["counts"]["Services"]["improved"], 1)
            self.assertEqual(report["counts"]["Services"]["decoder_top1"], 1)
            self.assertEqual(cascade_answers(rows, answers, 2, 0.02)[0]["prediction"], "500")
            with self.assertRaisesRegex(ValueError, "changed prompts"):
                decode_mode(*args[:4], {**lock, "k": 1}, *args[5:])

import tempfile
import unittest
from pathlib import Path

from avito_price.data import NONE, Dialogue, Message
from avito_price.final import run, validate_menu
from avito_price.pair_io import group


class FinalTest(unittest.TestCase):
    def setUp(self):
        self.d = Dialogue(0, "1", "Services", (Message(True, "500"), Message(False, "500 ₽")), NONE)
        self.row = dict(
            id="1",
            group=group(self.d),
            opts=[NONE, "500"],
            pool=[dict(text="500", message_index=1, start=0, end=3)],
        )

    def test_exact_buyer_span(self):
        validate_menu(self.d, self.row)
        for override in (dict(message_index=0), dict(end=4), dict(start=-1)):
            with self.assertRaises(ValueError):
                validate_menu(self.d, dict(self.row, pool=[dict(self.row["pool"][0], **override)]))

    def test_empty_menu(self):
        validate_menu(self.d, dict(self.row, pool=[], opts=[NONE]))

    def test_order_and_identity(self):
        for change in (dict(id="2"), dict(opts=["500", NONE]), dict(opts=[NONE, "500 ₽"])):
            with self.assertRaises(ValueError):
                validate_menu(self.d, dict(self.row, **change))

    def test_protect_previous_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "answer.csv").write_text("keep")
            with self.assertRaises(FileExistsError):
                run(None, None, root)
            self.assertEqual((root / "answer.csv").read_text(), "keep")

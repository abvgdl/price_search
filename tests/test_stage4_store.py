import unittest
from tempfile import TemporaryDirectory

from avito_price.stage4_store import Store


class Resume(unittest.TestCase):
    def test_interruption(self):
        with TemporaryDirectory() as d:
            store = Store(d, "test")
            store.checkpoint("a", 1, lambda p: p.write_bytes(b"epoch1"))
            store.put("a-0.pt", lambda p: p.write_bytes(b"uncommitted"))
            self.assertEqual(Store(d, "test").restore("a").read_bytes(), b"epoch1")
            store.checkpoint("a", 2, lambda p: p.write_bytes(b"epoch2"))
            path = store.restore("a")
            self.assertEqual(path.read_bytes(), b"epoch2")
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                store.restore("a")

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from avito_price.end2end import NONE, full, save


class FullTest(unittest.TestCase):
    def test_rerank_align_and_resume(self):
        names = ["R3", "V2", "P3", "L2"]
        seen = []

        def infer(weights, k, ds, groups):
            seen.append((k, [c.text for c in groups[0]]))
            return dict(
                R3=[[0.2, 0.9], []],
                V2=[[0.7, 0.1], []],
                P3=[[0.85], [0.12]],
                L2=[[0.1, 0.8, 0.1], []],
            )[k]

        opts = [[NONE, "12", "12к"], [NONE]]
        pool = [dict(opts=g, pool=[dict(text=t) for t in g[1:]]) for g in opts]
        groups = [[SimpleNamespace(**c) for c in r["pool"]] for r in pool]
        mask = np.array([[True] * len(g) + [False] * (9 - len(g)) for g in opts])
        data = ([None, None], pool, groups, mask, np.zeros((4, 1)))
        with TemporaryDirectory() as tmp, patch("avito_price.end2end.infer", infer):
            root = Path(tmp)
            (root / "inputs").mkdir()
            save(root / "inputs/models.json", {k: dict(sha=k) for k in names})
            x = full(root, None, "test", data)
            np.testing.assert_array_equal(x, full(root, None, "test", data))
            self.assertEqual(
                seen, [(k, opts[0][1:] if k == "R3" else ["12к", "12"]) for k in names]
            )
            np.testing.assert_allclose(x[:, 7], [0, 0.1, 0.7, 0])
            np.testing.assert_allclose(x[:, 15], [0.1, 0.1, 0.8, 0])

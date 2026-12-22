import unittest

import numpy as np

from avito_price.pair_dt_gate import design


class GateTest(unittest.TestCase):
    def test_gate_never_changes_top_and_handles_empty_menu(self):
        p = np.zeros((3, 9))
        p[0, :3] = [0.7, 0.1, 0.2]
        p[1, 0] = 1
        p[2, :2] = [0.2, 0.8]
        t = np.zeros_like(p)
        t[0, 1:3] = [0.9, 0.1]
        mask = p > 0
        top, x = design(p, {"qa": p}, mask, np.array(["Goods"] * 3), np.ones(3), t)
        self.assertEqual(top.tolist(), [2, 0, 1])
        self.assertEqual(x[0, 6], 0.1)
        self.assertTrue(np.isfinite(x).all())

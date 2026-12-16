import unittest

import numpy as np

from avito_price.pair_fusion import aligned, crossfit, review


class FusionTests(unittest.TestCase):
    def test_exact_alignment(self):
        a, b = aligned(
            [dict(opts=["NONE", "500", "500 ₽", "500р"])],
            [[dict(text="500 ₽"), dict(text="500")]],
            [[0.05, 0.95, 0.0]],
            "L2",
        )
        np.testing.assert_allclose(a[0, :4], [0.05, 0.0, 0.95, 0.0])
        self.assertEqual(b[0, :4].tolist(), [True, True, True, False])

    def test_review(self):
        answers = ["NONE", "NONE", "1", "1", "1", "1"]
        signals = (
            ["2"] * 4 + ["1", "1"],
            ["1", "1", "1", "2", "NONE", "NONE"],
            np.array([0.85, 0.1, 0.2, 0.9, 0.9, 0.2]),
            0.8,
        )
        self.assertEqual(review(answers, signals).tolist(), [True, False, False, True, False, True])

    def test_oof_isolation(self):
        mask = np.array([[True, True, False]] * 8)
        y = np.array([[True, False, False], [False, True, False]] * 4)
        x = np.arange(32).reshape(-1, 2)
        splits = [(list(range(4)), list(range(4, 8))), (list(range(4, 8)), list(range(4)))]
        for joint in (True, False):
            p = crossfit(x, mask, y, splits, joint)
            y2 = y.copy()
            y2[0] = y2[1]
            np.testing.assert_allclose(p[:4], crossfit(x, mask, y2, splits, joint)[:4])
            np.testing.assert_allclose(p.sum(1), 1)
            self.assertTrue((p[:, 2] == 0).all())

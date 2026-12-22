import unittest

import numpy as np

from avito_price.pair_calibration import binary, fit, quality, transform


class CalibrationTest(unittest.TestCase):
    def test_none_bias_changes_emission_only(self):
        p = np.array([[0.3, 0.2, 0.5, 0.0], [1.0, 0.0, 0.0, 0.0]])
        mask = p > 0
        q = transform(p, mask, [0.6, 2.0])
        self.assertEqual(q[0].argmax(), 0)
        self.assertGreater(q[0, 2], q[0, 1])
        np.testing.assert_allclose(q.sum(1), 1)
        self.assertTrue((q[~mask] == 0).all())
        np.testing.assert_array_equal(transform(p, mask, [0.6, 0]).argmax(1), p.argmax(1))

    def test_training_scope(self):
        p = binary(np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.8]))
        y = binary(np.array([1, 0, 1, 0, 1, 1])).astype(bool)
        y[4] = False
        mask = np.ones_like(y)
        ab = fit(p, mask, y, np.arange(5), "bias")
        y[5] = ~y[5]
        np.testing.assert_allclose(fit(p, mask, y, np.arange(4), "bias"), ab)
        self.assertAlmostEqual(transform(p, mask, ab)[0, 1], 0.5, places=4)
        self.assertEqual(quality(p, y)["n"], 5)
        self.assertEqual(fit(p, mask, y, np.arange(4), "temp")[1], 0.0)

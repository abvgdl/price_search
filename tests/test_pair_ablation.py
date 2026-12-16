import unittest

import numpy as np

from avito_price.pair_ablation import add_validator, splits_for


class TestPairAblation(unittest.TestCase):
    def test_oof_exclusion(self):
        pool = [dict(group=str(i)) for i in range(10)]
        folds = dict(outer=[[i, i + 5] for i in range(5)], excluded=[0])
        splits = list(splits_for(pool, folds))
        self.assertIn(0, splits[0][1])
        for fit, test in splits:
            self.assertNotIn(0, fit)
            self.assertFalse(set(test).intersection(fit))
        pool[2]["group"] = pool[3]["group"]
        with self.assertRaises(AssertionError):
            list(splits_for(pool, folds))

    def test_validator_scores(self):
        mask = np.array([[True, False, False], [True, True, True]])
        ps, raw = {}, {}
        add_validator(ps, raw, [[], [0.8, 0.4]], mask)
        np.testing.assert_allclose(raw["validator"], [[1, 0, 0], [0.2, 0.8, 0.4]])
        np.testing.assert_allclose(ps["validator"].sum(axis=1), [1, 1])
        self.assertEqual(ps["validator"][0, 1], 0.0)
        with self.assertRaises(AssertionError):
            add_validator(ps, raw, [[], [0.8]], mask)

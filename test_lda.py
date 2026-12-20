import unittest
import numpy as np
from lda import (business_indicator_component, basel_comparison, aggregate,
                 synthetic_data, fit_models, simulate, tail_metrics)


class ModelChecks(unittest.TestCase):
    def test_bic_boundaries(self):
        for bi, expected in [(0, 0), (1e9, 120e6), (2e9, 270e6),
                             (30e9, 4470e6), (31e9, 4650e6)]:
            self.assertAlmostEqual(business_indicator_component(bi), expected)
        with self.assertRaises(ValueError):
            business_indicator_component(-1)

    def test_neutral_multiplier(self):
        result = basel_comparison(2e9, 270e6 / 15)
        self.assertAlmostEqual(result['internal_loss_multiplier'], 1)
        self.assertAlmostEqual(result['capital'], 270e6)

    def test_zero_event_years(self):
        np.testing.assert_array_equal(aggregate(np.array([0, 2, 0, 1]), np.array([3., 4., 8.])), [0, 7, 0, 8])
        np.testing.assert_array_equal(aggregate(np.zeros(3, dtype=int), np.array([])), [0, 0, 0])

    def test_fit_and_simulation(self):
        events, annual = synthetic_data()
        self.assertEqual(int(annual.event_count.sum()), len(events))
        f, s, scores = fit_models(annual.event_count.to_numpy(), events.loss_usd.to_numpy())
        self.assertTrue(np.isfinite(scores.aic).all())
        for fn, fp in f.items():
            for sn, sp in s.items():
                a = simulate(fn, sn, fp, sp, 123, n=5000)
                np.testing.assert_array_equal(a, simulate(fn, sn, fp, sp, 123, n=5000))
                self.assertTrue((a >= 0).all())
                m = tail_metrics(a)
                self.assertLessEqual(m['var_mc_ci_low'], m['var_999'])
                self.assertLessEqual(m['var_999'], m['var_mc_ci_high'])
                self.assertGreaterEqual(m['expected_shortfall_999'], m['var_999'])


if __name__ == '__main__':
    unittest.main()

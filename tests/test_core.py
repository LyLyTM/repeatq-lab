import math
import unittest

import numpy as np

from repeatq_lab.core import (
    accuracy,
    alg2_factor,
    c_star,
    d_values,
    deficit,
    equal_caps,
    even_cap_factors,
    f_star,
    f_tau,
    majority_factor,
    psi_alg2_enum,
    psi_baseline,
    psi_majority,
    psi_majority_or_random,
    psi_optimal_enum,
    psi_oracle,
    psi_plugin,
    ratio_spread,
    two_stage_c,
    two_stage_params,
    worst_theta_gain,
)


class TestDValues(unittest.TestCase):
    def test_small_values(self):
        self.assertTrue(np.allclose(d_values(3), [1.0, 5 / 3]))
        self.assertTrue(np.allclose(d_values(5), [1.0, 1.4, 2.2]))
        self.assertAlmostEqual(d_values(7)[3], 2.657142857142857)

    def test_increasing_and_starts_at_one(self):
        for k in (3, 5, 11, 101, 1001):
            d = d_values(k)
            self.assertEqual(d[0], 1.0)
            self.assertTrue(np.all(np.diff(d) > 0))

    def test_majority_identity(self):
        # E[sign(2u-K)] = mu * E[D_K(u)]
        for k, mu in [(3, 0.4), (7, -0.6), (21, 0.2)]:
            from repeatq_lab.core import binom_pmf

            pmf = binom_pmf(k, (1 + mu) / 2)
            sign_mean = sum(p * (1 if 2 * u > k else -1) for u, p in enumerate(pmf))
            self.assertAlmostEqual(sign_mean, mu * majority_factor(k, mu), places=10)


class TestOptimalRule(unittest.TestCase):
    def test_f_star_cells_from_paper(self):
        # K=7, splits (5-2, 4-3): smaller-margin score 11/105
        f = f_star([4, 5], [7, 7])
        self.assertAlmostEqual(f[0], 11 / 105, places=12)
        self.assertAlmostEqual(f[1], 1.0, places=12)
        # K=11, splits (7-4, 6-5): score -31/1155 (minority favoured)
        f = f_star([6, 7], [11, 11])
        self.assertAlmostEqual(f[0], -31 / 1155, places=12)
        # K=5, splits (4-1, 3-2): correction exactly offsets, f = xbar = 0.2
        f = f_star([3, 4], [5, 5])
        self.assertAlmostEqual(f[0], 0.2, places=12)

    def test_unanimous_reverts_to_single_response(self):
        f = f_star([7, 4], [7, 7])
        self.assertTrue(np.allclose(f, [1.0, 1 / 7]))

    def test_mean_prediction_is_c_star_mu(self):
        for mu, caps in [
            ([0.8, 0.4], [3, 3]),
            ([0.6, -0.2, 0.3], [5, 5, 5]),
            ([0.5, 0.5], [7, 7]),
            ([0.9, 0.1], [3, 9]),
            ([0.3, -0.7, 0.1], [3, 5, 7]),
        ]:
            psi = psi_optimal_enum(mu, caps)
            self.assertTrue(np.allclose(psi, c_star(mu, caps) * np.array(mu), atol=1e-10))
            self.assertTrue(np.all(np.abs(psi) <= 1.0 + 1e-12))

    def test_k3_closed_form(self):
        mu = [0.8, 0.4, -0.3]
        q = math.prod(1 - m * m for m in mu)
        self.assertAlmostEqual(c_star(mu, [3] * 3), 1 + 0.5 * 0.75**2 * q, places=12)

    def test_cap_one_kills_gain(self):
        self.assertAlmostEqual(c_star([0.6, 0.2], [1, 101]), 1.0, places=12)

    def test_deterministic_question_kills_gain(self):
        self.assertAlmostEqual(c_star([1.0, 0.2], [21, 21]), 1.0, places=12)

    def test_c_star_between_one_and_oracle(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            n = int(rng.integers(2, 6))
            mu = rng.uniform(-0.95, 0.95, size=n)
            caps = [int(2 * rng.integers(1, 8) + 1) for _ in range(n)]
            c = c_star(mu, caps)
            self.assertGreaterEqual(c, 1.0 - 1e-12)
            self.assertLessEqual(c, 1.0 / np.max(np.abs(mu)) + 1e-9)


class TestExample1(unittest.TestCase):
    def test_majority_hurts_optimal_helps(self):
        mu = [0.8, 0.4]  # yes-probabilities 0.9 and 0.7
        theta = (1, -1)
        base = accuracy(mu, theta, psi_baseline(mu))
        self.assertAlmostEqual(base, 0.6)
        maj101 = accuracy(mu, theta, psi_majority(mu, [101, 101]))
        self.assertLess(maj101, 0.51)  # tends to 0.5
        opt101 = accuracy(mu, theta, c_star(mu, [101, 101]) * np.array(mu))
        self.assertGreater(opt101, 0.62)
        self.assertAlmostEqual(accuracy(mu, theta, psi_oracle(mu)), 0.625)


class TestNonDominatingBaselines(unittest.TestCase):
    def test_majority_ratio_spread(self):
        mu = [0.8, 0.4]
        self.assertGreater(ratio_spread(mu, psi_majority(mu, [9, 9])), 0.1)
        self.assertLess(worst_theta_gain(mu, psi_majority(mu, [9, 9])), 0)

    def test_plugin_breaks_dominance_at_k5(self):
        mu = [0.6, 0.2]
        self.assertGreater(ratio_spread(mu, psi_plugin(mu, [5, 5])), 0.01)
        # at K=3 plug-in coincides with the optimal rule
        self.assertAlmostEqual(ratio_spread(mu, psi_plugin(mu, [3, 3])), 0.0, places=9)

    def test_majority_or_random_optimal_only_k3_k5(self):
        mu = [0.6, 0.2]
        for k in (3, 5):
            psi = psi_majority_or_random(mu, [k, k])
            self.assertTrue(np.allclose(psi, c_star(mu, [k, k]) * np.array(mu), atol=1e-10))
        psi7 = psi_majority_or_random(mu, [7, 7])
        self.assertGreater(ratio_spread(mu, psi7), 0.001)


class TestAlgorithm2(unittest.TestCase):
    def test_factor_matches_enumeration(self):
        for mu, r in [([0.8, 0.4], 1), ([0.8, 0.4], 2),
                      ([0.6, 0.2, -0.3], 1), ([0.6, 0.2, -0.3], 2),
                      ([0.6, 0.2, -0.3], 3)]:
            psi = psi_alg2_enum(mu, r)
            self.assertTrue(np.allclose(psi, alg2_factor(mu, r) * np.array(mu), atol=1e-10))


class TestTwoStageAndLimits(unittest.TestCase):
    def test_params_match_paper_fig4(self):
        self.assertEqual([two_stage_params(3, b)[0] for b in (100, 300, 1000, 3000, 10000)],
                         [3, 5, 9, 17, 33])

    def test_f_tau_value(self):
        self.assertAlmostEqual(f_tau(0.6, 0.0), 1.064, places=3)
        self.assertLess(f_tau(0.6, 2.0), f_tau(0.6, 0.0))

    def test_fig3_gap_reproduction(self):
        # paper: largest |sqrt(B) eta - F_0.6(h)| on h grid = 0.078/0.022/0.008
        for budget, expected in [(50, 0.078), (202, 0.022), (802, 0.008)]:
            k = budget // 2
            gaps = []
            for h in np.arange(0, 4.0001, 0.02):
                mu = [0.6 + h / (2 * math.sqrt(budget)), 0.6 - h / (2 * math.sqrt(budget))]
                eta = deficit(mu, c_star(mu, [k, k]))
                gaps.append(abs(math.sqrt(budget) * eta - f_tau(0.6, h)))
            self.assertAlmostEqual(max(gaps), expected, delta=0.002)

    def test_two_stage_beats_equal_at_large_budget_separated(self):
        mu = [0.6, 0.6, 0.2]
        c_two, caps = two_stage_c(mu, 3000)
        c_eq = c_star(mu, equal_caps(3, 3000))
        self.assertGreater(c_two, c_eq)
        self.assertGreater(caps[0], caps[2])

    def test_even_caps_cross(self):
        cp, cm = even_cap_factors([0.6, 0.4])
        self.assertGreater(cp, cm)
        cp2, cm2 = even_cap_factors([0.6, -0.4])
        self.assertLess(cp2, cm2)
        self.assertAlmostEqual(cp, cm2, places=12)


if __name__ == "__main__":
    unittest.main()

import random
import unittest
from fractions import Fraction as F

from mwclust_lab import (Design, Estimators, balanced, sparse_panel,
                         ring_panel, x_checker, x_alternating, x_sparse,
                         cg_minque, dist_iid, covariance, exact_moments,
                         analytic_mean, diagnostics)
from mwclust_lab.core import (
    matmul, matvec, dot, transpose, eye, omega_matrix, estimator_matrices,
    spec_iid, spec_row_col_idio, spec_factor, moments_exact, coverage_exact,
    FloatEstimators, moments_float, mc_gaussian, _bareiss_solve)


def bal(R, C, fe="twoway"):
    obs = balanced(R, C)
    return Design(obs, x_checker(obs), fe)


class TestDesign(unittest.TestCase):
    def test_residual_maker_projection(self):
        d = bal(4, 4)
        self.assertEqual(matmul(d.M, d.M), d.M)
        self.assertEqual(transpose(d.M), d.M)
        for w in d.W:
            self.assertEqual(matvec(d.M, w), [F(0)] * d.n)

    def test_omega_properties(self):
        d = bal(4, 5)
        self.assertEqual(matvec(d.M, d.omega), d.omega)   # M omega = omega
        self.assertEqual(dot(d.x, d.omega), F(1))

    def test_leverage_sums_to_rank(self):
        for d in (bal(4, 4), bal(3, 5, "row"),
                  Design(ring_panel(6), x_alternating(ring_panel(6)))):
            self.assertEqual(sum(d.leverage), F(d.rank))

    def test_singleton_leverage_one(self):
        obs = balanced(3, 3) + [(9, 9)]
        d = Design(obs, x_alternating(obs), "twoway")
        self.assertEqual(d.leverage[-1], F(1))
        self.assertEqual(d.M[-1], [F(0)] * d.n)

    def test_x_spanned_raises(self):
        obs = balanced(3, 3)
        with self.assertRaises(ValueError):
            Design(obs, [F(i) for i, _ in obs], "row")


class TestMinque(unittest.TestCase):
    def test_gq_equals_b_exact(self):
        designs = [bal(3, 3), bal(4, 4), bal(4, 4, "intercept"),
                   Design(ring_panel(6), x_alternating(ring_panel(6))),
                   Design(sparse_panel(5, 5, lambda i, f: (i * 7 + f * 3) % 5 < 3),
                          x_checker(sparse_panel(5, 5,
                                                 lambda i, f: (i * 7 + f * 3) % 5 < 3)))]
        for d in designs:
            est = Estimators(d)
            self.assertEqual(matvec(est.G, est.q_minque), est.b)

    def test_omega_matrix_conditions(self):
        d = bal(4, 4)
        est = Estimators(d)
        Om = omega_matrix(d.M, est.q_minque, est.pairs, d.n)
        for a, b in est.pairs:  # condition (B)
            self.assertEqual(Om[a][b], d.omega[a] * d.omega[b])
        self.assertEqual(matmul(matmul(d.M, Om), d.M), Om)  # condition (A)

    def test_q_symmetric(self):
        d = Design(sparse_panel(5, 5, lambda i, f: (i * 7 + f * 3) % 5 < 3),
                   x_alternating(sparse_panel(5, 5,
                                              lambda i, f: (i * 7 + f * 3) % 5 < 3)))
        est = Estimators(d)
        qd = dict(zip(est.pairs, est.q_minque))
        for (a, b), w in qd.items():
            self.assertEqual(qd[(b, a)], w)

    def test_cg_matches_exact(self):
        d = Design(sparse_panel(5, 5, lambda i, f: (i * 7 + f * 3) % 5 < 3),
                   x_alternating(sparse_panel(5, 5,
                                              lambda i, f: (i * 7 + f * 3) % 5 < 3)))
        est = Estimators(d)
        qf, iters, resid = cg_minque(d, est.pairs)
        self.assertLess(resid, 1e-11)
        self.assertLess(max(abs(float(a) - b)
                            for a, b in zip(est.q_minque, qf)), 1e-9)

    def test_cg_balanced_few_iterations(self):
        d = bal(6, 6)
        fe = FloatEstimators(d)
        self.assertLessEqual(fe.cg_iters, 3)

    def test_bareiss_random_systems(self):
        rng = random.Random(1)
        for _ in range(200):
            n, m = rng.randint(1, 9), rng.randint(1, 9)
            A = [[rng.randint(-3, 3) for _ in range(m)] for _ in range(n)]
            x0 = [rng.randint(-2, 2) for _ in range(m)]
            b = [int(v) for v in matvec([[F(v) for v in r] for r in A],
                                        [F(v) for v in x0])]
            x = _bareiss_solve(A, b)
            self.assertEqual(matvec([[F(v) for v in r] for r in A], x),
                             [F(v) for v in b])


class TestMoments(unittest.TestCase):
    def test_minque_and_bad_unbiased_everywhere(self):
        cases = []
        d = bal(4, 4)
        cases += [(d, spec_factor(d, sigma_c=F(2))),
                  (d, spec_factor(d, sigma_c=F(0))),
                  (d, spec_row_col_idio(d)),
                  (d, spec_iid(d, [F(2) ** (k % 4 - 1) for k in range(16)]))]
        d2 = Design(ring_panel(8), x_alternating(ring_panel(8)))
        cases.append((d2, spec_row_col_idio(d2)))
        d3 = bal(4, 4, "row")
        cases.append((d3, spec_factor(d3, sigma_c=F(3))))
        for d, spec in cases:
            m = moments_exact(d, Estimators(d), spec)
            self.assertEqual(m["minque"]["mean"], m["V"])
            self.assertEqual(m["bad"]["mean"], m["V"])

    def test_naive_equals_cgm_matrix(self):
        for d in (bal(4, 4), bal(4, 4, "intercept"),
                  Design(ring_panel(6), x_alternating(ring_panel(6)))):
            A = estimator_matrices(d, Estimators(d))
            self.assertEqual(A["naive"], A["cgm"])

    def test_diag_equals_minque_sparse_and_ring(self):
        obs = sparse_panel(5, 5, lambda i, f: (i * 7 + f * 3) % 5 < 3)
        for d in (Design(obs, x_alternating(obs)),
                  Design(ring_panel(6), x_alternating(ring_panel(6)))):
            A = estimator_matrices(d, Estimators(d))
            self.assertEqual(A["diag"], A["minque"])

    def test_diag_unbiased_iid_and_exchangeable_biased_factor(self):
        d = bal(4, 4)
        est = Estimators(d)
        m = moments_exact(d, est, spec_iid(d, [F(2) ** (k % 4 - 1)
                                               for k in range(16)]))
        self.assertEqual(m["diag"]["mean"], m["V"])
        m = moments_exact(d, est, spec_row_col_idio(d))
        self.assertEqual(m["diag"]["mean"], m["V"])  # exchangeable
        m = moments_exact(d, est, spec_factor(d, sigma_c=F(2)))
        self.assertLess(m["diag"]["mean"], m["V"] * F(3, 5))

    def test_naive_understates_with_fe(self):
        d = bal(4, 4)
        m = moments_exact(d, Estimators(d), spec_factor(d, sigma_c=F(2)))
        self.assertLess(m["naive"]["bias_ratio"], F(9, 10))
        self.assertGreater(m["dof"]["bias_ratio"], F(7, 5))

    def test_moments_match_enumeration(self):
        obs = balanced(3, 2)
        d = Design(obs, x_checker(obs), "twoway")
        est = Estimators(d)
        dist = dist_iid(d)
        enum = exact_moments(d, est, dist)
        mono = moments_exact(d, est, spec_iid(d))
        self.assertEqual(enum["V"], mono["V"])
        for k in ("minque", "naive", "diag", "bad", "cgm"):
            self.assertEqual(enum[k]["mean"], mono[k]["mean"])
            self.assertEqual(enum[k]["var"], mono[k]["var"])

    def test_analytic_mean_matches(self):
        obs = balanced(3, 3)
        d = Design(obs, x_checker(obs), "twoway")
        est = Estimators(d)
        dist = dist_iid(d, [F(k + 1) for k in range(9)])
        Sigma = covariance(dist, d.n)
        mono = moments_exact(d, est, spec_iid(d, [F(k + 1) for k in range(9)]))
        self.assertEqual(analytic_mean(d, est.q_minque, est.pairs, Sigma),
                         mono["V"])
        self.assertEqual(analytic_mean(d, est.q_naive, est.pairs, Sigma),
                         mono["naive"]["mean"])

    def test_values_match_matrices(self):
        d = bal(3, 4)
        est = Estimators(d)
        rng = random.Random(5)
        e = [F(rng.randint(-3, 3)) for _ in range(d.n)]
        vals = est.values(e)
        for name, A in estimator_matrices(d, est).items():
            self.assertEqual(vals[name], dot(e, matvec(A, e)))

    def test_coverage_exact_small(self):
        d = bal(3, 3)
        est = Estimators(d)
        cov = coverage_exact(d, est, spec_factor(d, sigma_c=F(2)))
        self.assertEqual(cov["n_assign"], 2 ** 18)
        self.assertEqual(cov["bad"]["coverage"], F(1))
        self.assertGreaterEqual(cov["minque"]["coverage"], F(99, 100))
        self.assertGreater(cov["naive"]["p_neg"], F(0))

    def test_t_misspecification_bias(self):
        d = bal(4, 4, "row")
        spec = spec_factor(d, sigma_c=F(2))
        m_diag = moments_exact(d, Estimators(d, "diag"), spec)
        m_two = moments_exact(d, Estimators(d, "twoway"), spec)
        self.assertLess(m_diag["minque"]["bias_ratio"], F(3, 4))
        self.assertEqual(m_two["minque"]["mean"], m_two["V"])

    def test_float_moments_match_exact(self):
        d = bal(4, 4)
        spec = spec_factor(d, sigma_c=F(2))
        exact = moments_exact(d, Estimators(d), spec)
        fl = moments_float(d, FloatEstimators(d), spec)
        self.assertAlmostEqual(fl["V"], float(exact["V"]), places=9)
        for k in ("minque", "naive", "diag"):
            self.assertAlmostEqual(fl[k]["bias_ratio"],
                                   float(exact[k]["bias_ratio"]), places=8)
            self.assertAlmostEqual(fl[k]["mse"],
                                   float(exact[k]["mse"]), places=7)


class TestDiagnostics(unittest.TestCase):
    def test_assumption1_checker(self):
        d = bal(4, 4)
        dg = diagnostics(d, Estimators(d))
        self.assertEqual(dg["assumption1"], F(7, 16))

    def test_g_eigenvalues_in_unit_interval(self):
        d = bal(3, 4)
        dg = diagnostics(d, Estimators(d))
        self.assertGreater(dg["g_zero_eigs"], 0)   # singular with FE
        self.assertGreater(dg["g_min_pos_eig"], 0.3)
        self.assertLessEqual(dg["g_min_pos_eig"], 1.0)

    def test_mc_gaussian_sanity(self):
        d = bal(4, 4)
        fe = FloatEstimators(d)
        mc = mc_gaussian(d, fe, spec_factor(d, sigma_c=F(2)),
                         draws=4000, seed=11)
        self.assertAlmostEqual(mc["minque"]["bias_ratio"], 1.0, delta=0.06)
        self.assertEqual(mc["bad"]["coverage"], 1.0)
        self.assertLess(mc["diag"]["bias_ratio"], 0.65)


if __name__ == "__main__":
    unittest.main()

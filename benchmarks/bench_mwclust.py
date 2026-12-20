"""Benchmarks for mwclust-lab: 15 tables.

Exact tables use Fraction monomial algebra (bias/RMSE are rational);
float tables use conjugate-gradient MINQUE weights (paper Section 2.3);
MC tables use Gaussian shocks with a fixed seed.  Run:
    python3 benchmarks/bench_mwclust.py
"""
import random
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mwclust_lab import (Design, Estimators, balanced, sparse_panel,
                         ring_panel, x_checker, x_alternating, x_sparse,
                         diagnostics)
from mwclust_lab.core import (spec_iid, spec_row_col_idio, spec_factor,
                              moments_exact, coverage_exact,
                              FloatEstimators, moments_float, mc_gaussian,
                              estimator_matrices, matvec)

NAMES = ["minque", "naive", "diag", "dof", "bad"]


def fmt_moments(tag, m):
    cells = " ".join(
        f"{k} {float(m[k]['bias_ratio']):.3f}/"
        f"{float(m[k]['mse']) ** 0.5 / float(m['V']):.3f}" for k in NAMES)
    print(f"{tag:<34s} V={float(m['V']):7.3f}  {cells}")


def bal(R, C, fe="twoway"):
    obs = balanced(R, C)
    return Design(obs, x_checker(obs), fe)


def main():
    t0 = time.time()
    print("E[Vhat]/V / RMSE(Vhat)/V per estimator "
          "(minque naive=CGM diag=CJN-like dof bad)")

    print("\n== 1. Exact identities ==")
    d = bal(4, 4)
    est = Estimators(d)
    A = estimator_matrices(d, est)
    print("G q* = b exactly:", matvec(est.G, est.q_minque) == est.b,
          "| A_naive == A_CGM:", A["naive"] == A["cgm"],
          "| A_diag == A_minque (bal4x4):", A["diag"] == A["minque"])
    obs = sparse_panel(5, 5, lambda i, f: (i * 7 + f * 3) % 5 < 3)
    d_sp = Design(obs, x_alternating(obs))
    A_sp = estimator_matrices(d_sp, Estimators(d_sp))
    d_ring = Design(ring_panel(6), x_alternating(ring_panel(6)))
    A_ring = estimator_matrices(d_ring, Estimators(d_ring))
    print("A_diag == A_minque (sparse5x5):", A_sp["diag"] == A_sp["minque"],
          "| (ring6):", A_ring["diag"] == A_ring["minque"])

    print("\n== 2. Factor errors, sigma_c sweep (bal4x5, two-way FE, exact) ==")
    d = bal(4, 5)
    est = Estimators(d)
    for sc in [F(0), F(1, 2), F(1), F(2), F(4)]:
        fmt_moments(f"sigma_c={float(sc)}",
                    moments_exact(d, est, spec_factor(d, sigma_c=sc)))

    print("\n== 3. Adding fixed effects (bal4x4, sigma_c=2, exact) ==")
    for fe in ["none", "intercept", "row", "twoway"]:
        d = bal(4, 4, fe)
        fmt_moments(f"fe={fe} rank={d.rank}",
                    moments_exact(d, Estimators(d),
                                  spec_factor(d, sigma_c=F(2))))

    print("\n== 4. Many random controls (bal5x4, sigma_c=2, float CG) ==")
    obs = balanced(5, 4)
    rng = random.Random(7)
    cols = [[F(rng.choice([-1, 0, 1])) for _ in obs] for _ in range(12)]
    for k in [0, 3, 6, 9, 12]:
        d = Design(obs, x_checker(obs), "intercept", extra_cols=cols[:k])
        fmt_moments(f"controls={k} rank={d.rank} maxlev="
                    f"{float(max(d.leverage)):.2f}",
                    moments_float(d, FloatEstimators(d),
                                  spec_factor(d, sigma_c=F(2))))

    print("\n== 5. Sparse / unbalanced panels (row+col+idio, exact) ==")
    panels = [("ring6", ring_panel(6)), ("ring8", ring_panel(8)),
              ("sparse5x5", sparse_panel(5, 5,
                                         lambda i, f: (i * 7 + f * 3) % 5 < 3)),
              ("sparse6x6thin", sparse_panel(6, 6,
                                             lambda i, f: (i * 7 + f * 3) % 5 < 2)),
              ("hub", [(0, f) for f in range(6)]
               + [(i, 0) for i in range(1, 6)]
               + [(i, i) for i in range(1, 6)])]
    for tag, obs in panels:
        d = Design(obs, x_alternating(obs))
        est = Estimators(d)
        fmt_moments(f"{tag} n={d.n} rank={d.rank}",
                    moments_exact(d, est, spec_row_col_idio(d)))

    print("\n== 6. Heteroskedasticity / exchangeability (bal4x4 FE, exact) ==")
    d = bal(4, 4)
    est = Estimators(d)
    specs = [("iid homo", spec_iid(d)),
             ("iid hetero x2 steps",
              spec_iid(d, [F(2) ** (k % 4 - 1) for k in range(16)])),
             ("row+col+idio exch.", spec_row_col_idio(d)),
             ("row scales 1,2,4,8",
              spec_row_col_idio(d, row_scales=[F(1), F(2), F(4), F(8)])),
             ("idio hetero in row+col",
              spec_row_col_idio(d, idio_scales=[F(2) ** (k % 4 - 1)
                                                for k in range(16)])),
             ("factor sigma_c=0", spec_factor(d, sigma_c=F(0))),
             ("factor sigma_c=2", spec_factor(d, sigma_c=F(2)))]
    for tag, spec in specs:
        fmt_moments(tag, moments_exact(d, est, spec))

    print("\n== 7. Misspecified clustering set T (row FE, factor sc=2) ==")
    d = bal(4, 4, "row")
    for kind in ["diag", "row", "col", "twoway"]:
        fmt_moments(f"T={kind}",
                    moments_exact(d, Estimators(d, kind),
                                  spec_factor(d, sigma_c=F(2))))

    print("\n== 8. Size scaling (balanced RxR, FE, sigma_c=2, float CG) ==")
    for R in [3, 4, 5, 6, 8, 10]:
        d = bal(R, R)
        fe = FloatEstimators(d)
        fmt_moments(f"{R}x{R} n={d.n} pairs={len(fe.pairs)} cg={fe.cg_iters}",
                    moments_float(d, fe, spec_factor(d, sigma_c=F(2))))

    print("\n== 9. Exact CI coverage, Rademacher (bal3x3, z=1.96) ==")
    d = bal(3, 3)
    est = Estimators(d)
    for sc in [F(0), F(2)]:
        cov = coverage_exact(d, est, spec_factor(d, sigma_c=sc))
        cells = " ".join(f"{k} {float(cov[k]['coverage']):.3f}/"
                         f"{float(cov[k]['p_neg']):.3f}" for k in NAMES)
        print(f"sigma_c={float(sc)} coverage/P(neg): {cells}")

    print("\n== 10. MC Gaussian coverage (8000 draws, seed fixed) ==")
    for R, sc in [(4, 0), (4, 2), (6, 0), (6, 2), (8, 2)]:
        d = bal(R, R)
        mc = mc_gaussian(d, FloatEstimators(d),
                         spec_factor(d, sigma_c=F(sc)), draws=8000)
        cells = " ".join(f"{k} {mc[k]['bias_ratio']:.3f}/"
                         f"{mc[k]['coverage']:.3f}/{mc[k]['p_neg']:.3f}"
                         for k in NAMES)
        print(f"bal{R}x{R} sigma_c={sc} E/V/cov/Pneg: {cells}")

    print("\n== 11. Leverage extremes (exact) ==")
    cases = [("bal4x4", bal(4, 4), "factor2"),
             ("ring8", Design(ring_panel(8), x_alternating(ring_panel(8))),
              "rowcol"),
             ("sparse6x6thin",
              Design(sparse_panel(6, 6, lambda i, f: (i * 7 + f * 3) % 5 < 2),
                     x_alternating(sparse_panel(
                         6, 6, lambda i, f: (i * 7 + f * 3) % 5 < 2))),
              "rowcol"),
             ("bal3x3+singleton",
              Design(balanced(3, 3) + [(9, 9)],
                     x_alternating(balanced(3, 3) + [(9, 9)])), "rowcol")]
    for tag, d, kind in cases:
        est = Estimators(d)
        dg = diagnostics(d, est)
        spec = (spec_factor(d, sigma_c=F(2)) if kind == "factor2"
                else spec_row_col_idio(d))
        m = moments_exact(d, est, spec)
        print(f"{tag:<18s} n={d.n} rank={d.rank} maxlev="
              f"{float(dg['max_leverage']):.3f} offT={dg['off_T_norm']:.3f} "
              f"qmax={float(dg['q_max_abs']):.3f} "
              f"naive E/V={float(m['naive']['bias_ratio']):.3f} "
              f"minque RMSE/V={float(m['minque']['mse']) ** 0.5 / float(m['V']):.3f}")

    print("\n== 12. Treatment concentration / Assumption 1 (bal6x4) ==")
    obs = balanced(6, 4)
    xs = [("checker", x_checker(obs)),
          ("half rows x col parity",
           [F(1 if i < 3 and f % 2 == 0 else 0) for i, f in obs]),
          ("one row x col parity",
           [F(1 if i == 0 and f % 2 == 0 else 0) for i, f in obs]),
          ("sparse x (every 5th)", x_sparse(obs, 5))]
    for tag, x in xs:
        d = Design(obs, x)
        fe = FloatEstimators(d)
        m = moments_float(d, fe, spec_factor(d, sigma_c=F(2)))
        a1 = (sum(d.omega[a] ** 2 * d.omega[b] ** 2 for a, b in fe.pairs)
              / sum(w * w for w in d.omega) ** 2)
        print(f"{tag:<24s} A1={float(a1):.3f} V={m['V']:.3f} "
              f"minque RMSE/V={m['minque']['mse'] ** 0.5 / m['V']:.3f} "
              f"naive E/V={m['naive']['bias_ratio']:.3f}")

    print("\n== 13. G spectrum (exact G, Jacobi eigenvalues) ==")
    for tag, d in [("bal3x3 FE", bal(3, 3)), ("bal3x4 FE", bal(3, 4)),
                   ("ring6 FE", Design(ring_panel(6),
                                       x_alternating(ring_panel(6)))),
                   ("bal3x4 rowFE", bal(3, 4, "row"))]:
        dg = diagnostics(d, Estimators(d))
        print(f"{tag:<16s} pairs={dg['n_pairs']} zero_eigs={dg['g_zero_eigs']} "
              f"min_pos_eig={dg['g_min_pos_eig']:.4f} "
              f"offT={dg['off_T_norm']:.3f} A1={float(dg['assumption1']):.3f}")

    print("\n== 14. Conjugate-gradient scaling (float) ==")
    for R in [6, 10, 14]:
        d = bal(R, R)
        t = time.time()
        fe = FloatEstimators(d)
        print(f"balanced {R}x{R} n={d.n} pairs={len(fe.pairs)} "
              f"iters={fe.cg_iters} resid={fe.cg_resid:.1e} "
              f"t={time.time() - t:.2f}s")
    rng = random.Random(3)
    for R, C, p in [(12, 12, 0.3), (20, 20, 0.15)]:
        obs = [(i, f) for i in range(R) for f in range(C)
               if rng.random() < p]
        obs = sorted(set(obs) | {(i, i % C) for i in range(R)}
                     | {(i, (i + 1) % C) for i in range(R)})
        d = Design(obs, x_alternating(obs))
        t = time.time()
        fe = FloatEstimators(d)
        print(f"sparse {R}x{C} n={d.n} rank={d.rank} pairs={len(fe.pairs)} "
              f"iters={fe.cg_iters} resid={fe.cg_resid:.1e} "
              f"t={time.time() - t:.2f}s maxlev={float(max(d.leverage)):.3f}")

    print("\n== 15. Price of unbiasedness: RMSE ratios vs naive ==")
    scenarios = []
    d = bal(4, 4)
    scenarios.append(("bal4x4 factor sc=2", d, spec_factor(d, sigma_c=F(2))))
    scenarios.append(("bal4x4 factor sc=0", d, spec_factor(d, sigma_c=F(0))))
    d6 = bal(6, 6)
    scenarios.append(("bal6x6 factor sc=2", d6, spec_factor(d6, sigma_c=F(2))))
    d10 = bal(10, 10)
    scenarios.append(("bal10x10 factor sc=2", d10,
                      spec_factor(d10, sigma_c=F(2))))
    for tag, d, spec in scenarios:
        m = moments_float(d, FloatEstimators(d), spec)
        rmse = {k: m[k]["mse"] ** 0.5 / m["V"] for k in NAMES}
        print(f"{tag:<22s} " + " ".join(f"{k} {rmse[k]:.3f}" for k in NAMES)
              + f"  minque/naive={rmse['minque'] / rmse['naive']:.3f}")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

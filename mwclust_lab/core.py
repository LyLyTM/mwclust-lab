"""Exact-rational laboratory for multi-way clustering variance estimation.

Analogue of Jing & Mikusheva, "Variance estimation with multi-way
clustering and many regressors" (arXiv:2612.28905, submitted 17 Dec 2026).

Model (paper Section 2.1):  Y = beta*X + W*delta + e,  E[e|X,W]=0.
M = residual maker for controls W, omega = (X'MX)^{-1} M X, so
beta_hat - beta = omega'e and V = Var(omega'e) =
sum_{(l,m) in T} omega_l omega_m E[e_l e_m], where T records pairs whose
errors may be correlated (diagonal = independent, same row = one-way,
same row or column = two-way clustering).

Estimators are quadratic forms in residuals e_hat = M e:
  MINQUE  q* solves G q = S vec(omega omega'),  G = S (M (x) M) S'
          (paper eqs. (5)-(6)); minimum-norm solution q* = G^+ b.
  naive   q_lm = omega_l omega_m on T (plug-in residuals).
  bad     (omega'e_hat)^2 = (omega'e)^2, unbiased but inconsistent.
  CGM     two-way cluster sandwich on scores omega_l e_hat_l
          (row + column - intersection), Cameron-Gelbach-Miller style.
  diag    MINQUE computed as if errors were independent (T = diagonal),
          the Cattaneo-Jansson-Newey style analogue.
  dof     naive scaled by n/(n-rank(W)).

Everything is exact Fraction arithmetic.  Error distributions are finite
(Rademacher shocks, including the paper's worker-firm factor form
e_if = u_i v_f + c_f x_if + eps_if in discrete analogue), enumerated
completely, so bias / variance / MSE / negativity / exact CI coverage
of every estimator are rational numbers, not simulations.  Floats appear
only for eigenvalues, conjugate gradients, and square roots in reports.
"""
from fractions import Fraction
from itertools import product
import math

F = Fraction
ZERO = F(0)
ONE = F(1)


# ---------------------------------------------------------------- matrices
def zeros(n, m):
    return [[ZERO] * m for _ in range(n)]


def eye(n):
    A = zeros(n, n)
    for i in range(n):
        A[i][i] = ONE
    return A


def transpose(A):
    return [list(col) for col in zip(*A)] if A else []


def matmul(A, B):
    Bt = transpose(B)
    out = []
    for row in A:
        nz = [(k, a) for k, a in enumerate(row) if a != 0]
        out.append([sum(a * col[k] for k, a in nz) for col in Bt])
    return out


def matvec(A, v):
    return [sum(a * b for a, b in zip(row, v)) for row in A]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def solve_any(A, b):
    """One exact solution of A x = b (Gauss-Jordan, free vars = 0).

    Raises ValueError if inconsistent."""
    n = len(A)
    m = len(A[0]) if n else 0
    aug = [list(A[i]) + [b[i]] for i in range(n)]
    pivots = []
    r = 0
    for c in range(m):
        piv = next((i for i in range(r, n) if aug[i][c] != 0), None)
        if piv is None:
            continue
        aug[r], aug[piv] = aug[piv], aug[r]
        pv = aug[r][c]
        aug[r] = [v / pv for v in aug[r]]
        for i in range(n):
            if i != r and aug[i][c] != 0:
                f = aug[i][c]
                aug[i] = [a - f * bb for a, bb in zip(aug[i], aug[r])]
        pivots.append(c)
        r += 1
        if r == n:
            break
    for i in range(r, n):
        if all(aug[i][c] == 0 for c in range(m)) and aug[i][m] != 0:
            raise ValueError("inconsistent system")
    x = [ZERO] * m
    for i, c in enumerate(pivots):
        x[c] = aug[i][m]
    return x


def rank_and_basis(cols, n):
    """Independent subset of columns (each a length-n list)."""
    basis = []
    piv_rows = []
    work = []  # reduced basis vectors
    for col in cols:
        v = list(col)
        for w, pr in zip(work, piv_rows):
            if v[pr] != 0:
                f = v[pr]
                v = [a - f * b for a, b in zip(v, w)]
        pr = next((i for i in range(n) if v[i] != 0), None)
        if pr is None:
            continue
        pv = v[pr]
        v = [a / pv for a in v]
        work.append(v)
        piv_rows.append(pr)
        basis.append(col)
    return basis


def residual_maker(cols, n):
    """M = I - B (B'B)^{-1} B' for a basis B of span(cols). Exact."""
    basis = rank_and_basis(cols, n)
    if not basis:
        return eye(n), 0
    B = transpose(basis)  # n x k
    BtB = matmul(transpose(B), B)
    # inverse of BtB column by column
    k = len(basis)
    inv_cols = [solve_any(BtB, [ONE if i == j else ZERO for i in range(k)])
                for j in range(k)]
    BtB_inv = transpose(inv_cols)
    P = matmul(matmul(B, BtB_inv), transpose(B))
    M = [[(ONE if i == j else ZERO) - P[i][j] for j in range(n)]
         for i in range(n)]
    return M, k


# ------------------------------------------------------------------- design
class Design:
    """Panel design: observations (row, col), regressor x, controls W."""

    def __init__(self, obs, x, fe="twoway", extra_cols=()):
        self.obs = list(obs)
        self.n = len(obs)
        self.x = [F(v) for v in x]
        rows = sorted({i for i, _ in obs})
        cols_ = sorted({f for _, f in obs})
        self.rows, self.cols = rows, cols_
        W = []
        if fe in ("intercept",):
            W.append([ONE] * self.n)
        if fe in ("row", "twoway"):
            for i in rows:
                W.append([ONE if o[0] == i else ZERO for o in obs])
        if fe in ("col", "twoway"):
            for f in cols_:
                W.append([ONE if o[1] == f else ZERO for o in obs])
        W.extend([list(c) for c in extra_cols])
        self.W = W
        self.M, self.rank = residual_maker(W, self.n)
        Mx = matvec(self.M, self.x)
        denom = dot(self.x, Mx)
        if denom == 0:
            raise ValueError("x is spanned by controls")
        self.omega = [v / denom for v in Mx]
        self.leverage = [ONE - self.M[i][i] for i in range(self.n)]

    def pairs(self, kind):
        n, obs = self.n, self.obs
        if kind == "diag":
            return [(i, i) for i in range(n)]
        if kind == "row":
            return [(a, b) for a in range(n) for b in range(n)
                    if obs[a][0] == obs[b][0]]
        if kind == "col":
            return [(a, b) for a in range(n) for b in range(n)
                    if obs[a][1] == obs[b][1]]
        if kind == "twoway":
            return [(a, b) for a in range(n) for b in range(n)
                    if obs[a][0] == obs[b][0] or obs[a][1] == obs[b][1]]
        raise ValueError(kind)


def balanced(R, C):
    return [(i, f) for i in range(R) for f in range(C)]


def sparse_panel(R, C, keep):
    return [(i, f) for i in range(R) for f in range(C) if keep(i, f)]


def ring_panel(R):
    """Each row seen in two columns, each column in two rows (a cycle)."""
    obs = []
    for i in range(R):
        obs.append((i, i))
        obs.append((i, (i + 1) % R))
    return obs


def x_checker(obs):
    return [F((i + f) % 2) for i, f in obs]


def x_alternating(obs):
    return [F(k % 2) for k in range(len(obs))]


def x_row_treated(obs, treated_rows):
    return [ONE if i in treated_rows else ZERO for i, _ in obs]


def x_sparse(obs, every=3):
    return [ONE if k % every == 0 else ZERO for k in range(len(obs))]


# ------------------------------------------------------------------- MINQUE
def g_matrix(M, pairs):
    """G_{(a,b),(c,d)} = M[a][c] M[b][d]  (paper Section 3)."""
    return [[M[a][c] * M[b][d] for (c, d) in pairs] for (a, b) in pairs]


def _bareiss_solve(A, b):
    """One exact solution of integer system A x = b (fraction-free).

    Bareiss elimination keeps intermediate integers small; free variables
    are set to 0.  Raises ValueError if inconsistent."""
    n = len(A)
    m = len(A[0]) if n else 0
    aug = [list(A[i]) + [b[i]] for i in range(n)]
    pivots = []
    r = 0
    prev = 1
    for c in range(m):
        piv = next((i for i in range(r, n) if aug[i][c] != 0), None)
        if piv is None:
            continue
        aug[r], aug[piv] = aug[piv], aug[r]
        for i in range(r + 1, n):
            f = aug[i][c]
            for j in range(c, m + 1):
                aug[i][j] = (aug[i][j] * aug[r][c] - f * aug[r][j]) // prev
        prev = aug[r][c]
        pivots.append(c)
        r += 1
        if r == n:
            break
    for i in range(n):
        if all(aug[i][c] == 0 for c in range(m)) and aug[i][m] != 0:
            raise ValueError("inconsistent system")
    x = [ZERO] * m
    for i in range(len(pivots) - 1, -1, -1):
        c = pivots[i]
        s = F(aug[i][m]) - sum(F(aug[i][j]) * x[j] for j in range(c + 1, m))
        x[c] = s / aug[i][c]
    return x


def minque_weights(M, omega, pairs):
    """Minimum-norm solution q* of G q = S vec(omega omega').

    q* lies in range(G): write q* = G lam, then G^2 lam = b; any exact
    solution lam gives the same q*.  Solved fraction-free (Bareiss) on an
    integer rescaling.  Returns (q, G, b)."""
    from math import gcd
    G = g_matrix(M, pairs)
    b = [omega[a] * omega[bb] for (a, bb) in pairs]
    s = 1
    for row in G:
        for v in row:
            s = s * v.denominator // gcd(s, v.denominator)
    A = [[int(v * s) for v in row] for row in G]          # G = A / s
    A2 = matmul(A, A)                                     # G^2 = A2 / s^2
    L = 1
    for v in b:
        L = L * v.denominator // gcd(L, v.denominator)
    rhs = [int(v * L) * s * s for v in b]                 # A2 (L lam) = rhs
    lam = [v / L for v in _bareiss_solve(A2, rhs)]
    q = matvec(G, lam)
    return q, G, b


def omega_matrix(M, q, pairs, n):
    """Omega = M Q M where Q has q on pairs, 0 elsewhere (paper (5))."""
    Q = zeros(n, n)
    for w, (a, b) in zip(q, pairs):
        Q[a][b] += w
    return matmul(matmul(M, Q), M)


def cg_minque(design, pairs, tol=1e-12, max_iter=10000):
    """Conjugate gradients on G q = b using only MQM products (Sec. 2.3).

    Float version; returns (q_float, iterations, relative_residual)."""
    n, M, om = design.n, design.M, design.omega
    Mf = [[float(v) for v in row] for row in M]
    b = [float(om[a] * om[bb]) for (a, bb) in pairs]
    idx = {p: k for k, p in enumerate(pairs)}

    def apply_G(q):
        Q = [[0.0] * n for _ in range(n)]
        for w, (a, bb) in zip(q, pairs):
            Q[a][bb] += w
        # MQM: residualize columns then rows
        MQ = [[sum(Mf[i][k] * Q[k][j] for k in range(n)) for j in range(n)]
              for i in range(n)]
        MQM = [[sum(MQ[i][k] * Mf[j][k] for k in range(n)) for j in range(n)]
               for i in range(n)]
        return [MQM[a][bb] for (a, bb) in pairs]

    q = [0.0] * len(pairs)
    r = list(b)
    p = list(r)
    rs = sum(v * v for v in r)
    bnorm = math.sqrt(sum(v * v for v in b)) or 1.0
    it = 0
    while math.sqrt(rs) / bnorm > tol and it < max_iter:
        Gp = apply_G(p)
        alpha = rs / sum(pi * gi for pi, gi in zip(p, Gp))
        q = [qi + alpha * pi for qi, pi in zip(q, p)]
        r = [ri - alpha * gi for ri, gi in zip(r, Gp)]
        rs_new = sum(v * v for v in r)
        beta = rs_new / rs
        p = [ri + beta * pi for ri, pi in zip(r, p)]
        rs = rs_new
        it += 1
    return q, it, math.sqrt(rs) / bnorm


def jacobi_eigenvalues(A, sweeps=200):
    """Eigenvalues of a symmetric float matrix (cyclic Jacobi)."""
    n = len(A)
    a = [list(map(float, row)) for row in A]
    for _ in range(sweeps):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n)
                            for j in range(n) if i != j))
        if off < 1e-13:
            break
        for p in range(n - 1):
            for qq in range(p + 1, n):
                if abs(a[p][qq]) < 1e-300:
                    continue
                theta = 0.5 * math.atan2(2 * a[p][qq], a[qq][qq] - a[p][p]) \
                    if a[p][p] != a[qq][qq] else math.pi / 4
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    akp, akq = a[k][p], a[k][qq]
                    a[k][p] = c * akp - s * akq
                    a[k][qq] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[qq][k]
                    a[p][k] = c * apk - s * aqk
                    a[qq][k] = s * apk + c * aqk
    return sorted(a[i][i] for i in range(n))


# ---------------------------------------------------------------- estimators
class Estimators:
    """Precomputed quadratic-form weights for one design + pair set T."""

    def __init__(self, design, kind="twoway"):
        self.d = design
        self.kind = kind
        self.pairs = design.pairs(kind)
        self.q_minque, self.G, self.b = minque_weights(
            design.M, design.omega, self.pairs)
        self.q_naive = list(self.b)
        diag_pairs = design.pairs("diag")
        self.q_diag, _, _ = minque_weights(design.M, design.omega, diag_pairs)
        self.diag_pairs = diag_pairs

    def _quad(self, q, pairs, ehat):
        return sum(w * ehat[a] * ehat[b] for w, (a, b) in zip(q, pairs))

    def values(self, e):
        """All estimator values (Fraction) for one error draw e."""
        d = self.d
        ehat = matvec(d.M, e)
        om = d.omega
        scores = [om[i] * ehat[i] for i in range(d.n)]
        naive = self._quad(self.q_naive, self.pairs, ehat)
        # CGM two-way sandwich on scores
        def cluster_sum(key):
            groups = {}
            for s, o in zip(scores, d.obs):
                groups[key(o)] = groups.get(key(o), ZERO) + s
            return sum(v * v for v in groups.values())
        cgm = (cluster_sum(lambda o: o[0]) + cluster_sum(lambda o: o[1])
               - sum(s * s for s in scores))
        row_cl = cluster_sum(lambda o: o[0])
        dof = naive * F(d.n, d.n - d.rank) if d.n > d.rank else naive
        return {
            "minque": self._quad(self.q_minque, self.pairs, ehat),
            "naive": naive,
            "bad": dot(om, ehat) ** 2,
            "cgm": cgm,
            "rowcl": row_cl,
            "diag": self._quad(self.q_diag, self.diag_pairs, ehat),
            "dof": dof,
        }


# ------------------------------------------------------------- distributions
def rademacher_dist(n_shocks, fn):
    """Enumerate all 2^k sign vectors; fn(signs) -> error vector.

    Returns list of (e, prob) with exact Fraction probabilities."""
    out = []
    p = F(1, 2 ** n_shocks)
    for signs in product((ONE, -ONE), repeat=n_shocks):
        out.append((fn(list(signs)), p))
    return out


def dist_iid(design, scales=None):
    n = design.n
    scales = scales or [ONE] * n
    return rademacher_dist(n, lambda s: [scales[i] * s[i] for i in range(n)])


def dist_row_col_idio(design, a_row=ONE, a_col=ONE, a_idio=ONE,
                      row_scales=None, col_scales=None):
    rows, cols = design.rows, design.cols
    ri = {r: k for k, r in enumerate(rows)}
    ci = {c: k for k, c in enumerate(cols)}
    R, C, n = len(rows), len(cols), design.n
    rs = row_scales or [ONE] * R
    cs = col_scales or [ONE] * C

    def fn(s):
        return [a_row * rs[ri[i]] * s[ri[i]]
                + a_col * cs[ci[f]] * s[R + ci[f]]
                + a_idio * s[R + C + k]
                for k, (i, f) in enumerate(design.obs)]
    return rademacher_dist(R + C + n, fn)


def dist_factor(design, sigma_c=ONE, a_idio=ONE):
    """Discrete analogue of the paper's worker-firm simulation:
    e_if = u_i v_f + sigma_c * c_f x_if + eps_if, all Rademacher."""
    rows, cols = design.rows, design.cols
    ri = {r: k for k, r in enumerate(rows)}
    ci = {c: k for k, c in enumerate(cols)}
    R, C, n = len(rows), len(cols), design.n

    def fn(s):
        u, v, c, eps = s[:R], s[R:R + C], s[R + C:R + 2 * C], s[R + 2 * C:]
        return [u[ri[i]] * v[ci[f]] + sigma_c * c[ci[f]] * design.x[k]
                + a_idio * eps[k]
                for k, (i, f) in enumerate(design.obs)]
    return rademacher_dist(R + 2 * C + n, fn)


def covariance(dist, n):
    mu = [sum(p * e[i] for e, p in dist) for i in range(n)]
    return [[sum(p * (e[i] - mu[i]) * (e[j] - mu[j]) for e, p in dist)
             for j in range(n)] for i in range(n)]


# ------------------------------------------------------------------ moments
def exact_moments(design, est, dist, z=F(49, 25)):
    """Exact V and per-estimator E / Var / MSE / P(neg) / CI coverage.

    Coverage: P((omega'e)^2 <= z^2 max(Vhat,0)) by complete enumeration,
    an exact Fraction comparison (no square roots)."""
    om = design.omega
    V = sum(p * dot(om, e) ** 2 for e, p in dist)
    names = None
    acc = {}
    for e, p in dist:
        vals = est.values(e)
        if names is None:
            names = list(vals)
            acc = {k: {"mean": ZERO, "sq": ZERO, "neg": ZERO, "cov": ZERO}
                   for k in names}
        t2 = dot(om, e) ** 2
        for k, v in vals.items():
            a = acc[k]
            a["mean"] += p * v
            a["sq"] += p * (v - V) ** 2
            if v < 0:
                a["neg"] += p
            if t2 <= z * z * max(v, ZERO):
                a["cov"] += p
    out = {"V": V}
    for k in names:
        a = acc[k]
        var = a["sq"] - (a["mean"] - V) ** 2
        out[k] = {"mean": a["mean"], "bias_ratio": a["mean"] / V if V else None,
                  "var": var, "mse": a["sq"], "p_neg": a["neg"],
                  "coverage": a["cov"]}
    return out


def analytic_mean(design, q, pairs, Sigma):
    """E[sum q_lm ehat_l ehat_m] = sum q_lm (M Sigma M)_lm, exact."""
    MSM = matmul(matmul(design.M, Sigma), transpose(design.M))
    return sum(w * MSM[a][b] for w, (a, b) in zip(q, pairs))


def diagnostics(design, est):
    """Leverage / Assumption-1 ratio / G spectrum / noise norm."""
    om = design.omega
    pairs = est.pairs
    a1 = (sum(om[a] ** 2 * om[b] ** 2 for a, b in pairs)
          / dot(om, om) ** 2)
    Om = omega_matrix(design.M, est.q_minque, pairs, design.n)
    pair_set = set(pairs)
    off = sum(Om[i][j] ** 2 for i in range(design.n)
              for j in range(design.n) if (i, j) not in pair_set)
    eigs = jacobi_eigenvalues([[float(v) for v in row] for row in est.G]) \
        if len(pairs) <= 90 else []
    pos = [e for e in eigs if e > 1e-9]
    return {
        "n": design.n, "rank": design.rank, "n_pairs": len(pairs),
        "max_leverage": max(design.leverage),
        "mean_leverage": sum(design.leverage) / design.n,
        "assumption1": a1,
        "off_T_norm": math.sqrt(float(off)),
        "q_norm": math.sqrt(float(sum(w * w for w in est.q_minque))),
        "q_max_abs": max(abs(w) for w in est.q_minque),
        "g_min_pos_eig": min(pos) if pos else None,
        "g_zero_eigs": len(eigs) - len(pos) if eigs else None,
        "omega_norm2": dot(om, om),
    }


# ------------------------------------------------- estimator matrices A: e'Ae
def estimator_matrices(design, est):
    """Matrix A_k with Vhat_k = e' A_k e for every estimator."""
    d, n, M, om = design, design.n, design.M, design.omega

    def quad_form(q, pairs):
        Q = zeros(n, n)
        for w, (a, b) in zip(q, pairs):
            Q[a][b] += w
        return matmul(matmul(M, Q), M)

    def sandwich(K):
        DK = [[om[i] * K[i][j] * om[j] for j in range(n)] for i in range(n)]
        return matmul(matmul(M, DK), M)

    K_cgm = [[F((1 if d.obs[i][0] == d.obs[j][0] else 0)
                + (1 if d.obs[i][1] == d.obs[j][1] else 0)
                - (1 if i == j else 0)) for j in range(n)] for i in range(n)]
    K_row = [[ONE if d.obs[i][0] == d.obs[j][0] else ZERO
              for j in range(n)] for i in range(n)]
    A_naive = quad_form(est.q_naive, est.pairs)
    scale = F(n, n - d.rank) if n > d.rank else ONE
    return {
        "minque": quad_form(est.q_minque, est.pairs),
        "naive": A_naive,
        "bad": [[om[i] * om[j] for j in range(n)] for i in range(n)],
        "cgm": sandwich(K_cgm),
        "rowcl": sandwich(K_row),
        "diag": quad_form(est.q_diag, est.diag_pairs),
        "dof": [[scale * v for v in row] for row in A_naive],
    }


# ------------------------------------------- Rademacher monomial error specs
# A spec is (k, monos): k independent Rademacher shocks s_1..s_k and, per
# observation, a dict {frozenset(vars): coeff} giving e_l as a multilinear
# polynomial.  Monomials are orthonormal, so exact moments of any
# quadratic form e'Ae follow from its polynomial expansion: mean is the
# empty-monomial coefficient, variance the sum of squares of the rest.
def _mono(*vars_coeff):
    out = {}
    for vs, c in vars_coeff:
        if c != 0:
            key = frozenset(vs)
            out[key] = out.get(key, ZERO) + c
    return {k: v for k, v in out.items() if v != 0}


def spec_iid(design, scales=None):
    n = design.n
    scales = scales or [ONE] * n
    return n, [_mono(((i,), scales[i])) for i in range(n)]


def spec_row_col_idio(design, a_row=ONE, a_col=ONE, a_idio=ONE,
                      row_scales=None, col_scales=None, idio_scales=None):
    rows, cols = design.rows, design.cols
    ri = {r: k for k, r in enumerate(rows)}
    ci = {c: k for k, c in enumerate(cols)}
    R, C, n = len(rows), len(cols), design.n
    rs = row_scales or [ONE] * R
    cs = col_scales or [ONE] * C
    is_ = idio_scales or [ONE] * n
    monos = [_mono(((ri[i],), a_row * rs[ri[i]]),
                   ((R + ci[f],), a_col * cs[ci[f]]),
                   ((R + C + k,), a_idio * is_[k]))
             for k, (i, f) in enumerate(design.obs)]
    return R + C + n, monos


def spec_factor(design, sigma_c=ONE, a_idio=ONE, a_factor=ONE):
    """e_if = a_factor*u_i*v_f + sigma_c*c_f*x_if + a_idio*eps_if."""
    rows, cols = design.rows, design.cols
    ri = {r: k for k, r in enumerate(rows)}
    ci = {c: k for k, c in enumerate(cols)}
    R, C, n = len(rows), len(cols), design.n
    monos = [_mono(((ri[i], R + ci[f]), a_factor),
                   ((R + C + ci[f],), sigma_c * design.x[k]),
                   ((R + 2 * C + k,), a_idio))
             for k, (i, f) in enumerate(design.obs)]
    return R + 2 * C + n, monos


def _poly_quad(A, monos):
    """Polynomial (dict monomial->coeff) of e'Ae."""
    out = {}
    n = len(monos)
    for i in range(n):
        Ai = A[i]
        mi = monos[i]
        if not mi:
            continue
        for j in range(n):
            a = Ai[j]
            if a == 0:
                continue
            for vs1, c1 in mi.items():
                ac = a * c1
                for vs2, c2 in monos[j].items():
                    key = vs1 ^ vs2
                    out[key] = out.get(key, ZERO) + ac * c2
    return {k: v for k, v in out.items() if v != 0}


def _poly_linear(w, monos):
    out = {}
    for wi, mi in zip(w, monos):
        if wi == 0:
            continue
        for vs, c in mi.items():
            out[vs] = out.get(vs, ZERO) + wi * c
    return {k: v for k, v in out.items() if v != 0}


def moments_exact(design, est, spec):
    """Exact V and estimator mean/var/MSE via monomial algebra."""
    k, monos = spec
    t_poly = _poly_linear(design.omega, monos)
    V = sum(c * c for vs, c in t_poly.items() if vs)
    out = {"V": V, "n_shocks": k}
    for name, A in estimator_matrices(design, est).items():
        poly = _poly_quad(A, monos)
        mean = poly.get(frozenset(), ZERO)
        var = sum(c * c for vs, c in poly.items() if vs)
        out[name] = {"mean": mean,
                     "bias_ratio": mean / V if V else None,
                     "var": var, "mse": var + (mean - V) ** 2}
    return out


def coverage_exact(design, est, spec, z=1.96, max_shocks=20):
    """Exact P(neg) and CI coverage by enumerating all 2^k sign vectors
    (Gray code, float evaluation with reported decision margin; counts
    are exact whenever the margin is comfortably above float error)."""
    k, monos = spec
    if k > max_shocks:
        return None
    mats = estimator_matrices(design, est)
    polys = {"_t": _poly_linear(design.omega, monos)}
    for name, A in mats.items():
        polys[name] = _poly_quad(A, monos)
    # float terms per poly: list of (coeff, vars tuple); per-var index
    terms = {name: [(float(c), tuple(sorted(vs))) for vs, c in p.items()]
             for name, p in polys.items()}
    by_var = {name: [[] for _ in range(k)] for name in polys}
    for name, tl in terms.items():
        for ti, (c, vs) in enumerate(tl):
            for v in vs:
                by_var[name][v].append(ti)
    signs = [1.0] * k
    term_val = {name: [c for c, _ in tl] for name, tl in terms.items()}
    total = {name: sum(term_val[name]) for name in polys}
    names = [nm for nm in polys if nm != "_t"]
    neg = {nm: 0 for nm in names}
    cov = {nm: 0 for nm in names}
    margin = float("inf")
    total_assign = 1 << k

    def record():
        nonlocal margin
        t2 = total["_t"] ** 2
        for nm in names:
            v = total[nm]
            if v < 0:
                neg[nm] += 1
            gap = z * z * max(v, 0.0) - t2
            if abs(gap) < margin:
                margin = abs(gap)
            if gap >= 0:
                cov[nm] += 1

    record()
    prev_gray = 0
    for step in range(1, total_assign):
        gray = step ^ (step >> 1)
        flipped = (gray ^ prev_gray).bit_length() - 1
        prev_gray = gray
        signs[flipped] = -signs[flipped]
        for name in polys:
            tl, tv = terms[name], term_val[name]
            delta = 0.0
            for ti in by_var[name][flipped]:
                delta -= 2.0 * tv[ti]
                tv[ti] = -tv[ti]
            total[name] += delta
        record()
    return {"n_assign": total_assign, "margin": margin,
            **{nm: {"p_neg": F(neg[nm], total_assign),
                    "coverage": F(cov[nm], total_assign)} for nm in names}}


# ------------------------------------------------------ float path (larger n)
class FloatEstimators:
    """MINQUE weights by conjugate gradients (paper Section 2.3), float."""

    def __init__(self, design, kind="twoway", tol=1e-12):
        self.d = design
        self.kind = kind
        self.pairs = design.pairs(kind)
        self.q_minque, self.cg_iters, self.cg_resid = cg_minque(
            design, self.pairs, tol=tol)
        om = design.omega
        self.q_naive = [float(om[a] * om[b]) for a, b in self.pairs]
        self.diag_pairs = design.pairs("diag")
        self.q_diag, self.cg_iters_diag, _ = cg_minque(
            design, self.diag_pairs, tol=tol)


def _float_matrices(design, fest):
    d, n = design, design.n
    M = [[float(v) for v in row] for row in d.M]
    om = [float(v) for v in d.omega]

    def mm(A, B):
        Bt = list(zip(*B))
        return [[sum(a * b for a, b in zip(row, col)) for col in Bt]
                for row in A]

    def quad_form(q, pairs):
        Q = [[0.0] * n for _ in range(n)]
        for w, (a, b) in zip(q, pairs):
            Q[a][b] += w
        return mm(mm(M, Q), M)

    def sandwich(K):
        DK = [[om[i] * K[i][j] * om[j] for j in range(n)] for i in range(n)]
        return mm(mm(M, DK), M)

    K_cgm = [[float((d.obs[i][0] == d.obs[j][0])
                    + (d.obs[i][1] == d.obs[j][1]) - (i == j))
              for j in range(n)] for i in range(n)]
    K_row = [[1.0 if d.obs[i][0] == d.obs[j][0] else 0.0
              for j in range(n)] for i in range(n)]
    A_naive = quad_form(fest.q_naive, fest.pairs)
    scale = n / (n - d.rank) if n > d.rank else 1.0
    return {
        "minque": quad_form(fest.q_minque, fest.pairs),
        "naive": A_naive,
        "bad": [[om[i] * om[j] for j in range(n)] for i in range(n)],
        "cgm": sandwich(K_cgm),
        "rowcl": sandwich(K_row),
        "diag": quad_form(fest.q_diag, fest.diag_pairs),
        "dof": [[scale * v for v in row] for row in A_naive],
    }


def moments_float(design, fest, spec):
    """Float version of moments_exact (CG weights); same monomial algebra."""
    k, monos = spec
    fmonos = [{vs: float(c) for vs, c in m.items()} for m in monos]
    om = [float(v) for v in design.omega]
    t_poly = {}
    for wi, mi in zip(om, fmonos):
        for vs, c in mi.items():
            t_poly[vs] = t_poly.get(vs, 0.0) + wi * c
    V = sum(c * c for vs, c in t_poly.items() if vs)
    out = {"V": V, "n_shocks": k}
    for name, A in _float_matrices(design, fest).items():
        poly = {}
        n = design.n
        for i in range(n):
            for j in range(n):
                a = A[i][j]
                if a == 0.0:
                    continue
                for vs1, c1 in fmonos[i].items():
                    ac = a * c1
                    for vs2, c2 in fmonos[j].items():
                        key = vs1 ^ vs2
                        poly[key] = poly.get(key, 0.0) + ac * c2
        mean = poly.get(frozenset(), 0.0)
        var = sum(c * c for vs, c in poly.items() if vs)
        out[name] = {"mean": mean, "bias_ratio": mean / V if V else None,
                     "var": var, "mse": var + (mean - V) ** 2}
    return out


def mc_gaussian(design, fest, spec, draws=8000, seed=20261221, z=1.96):
    """Monte Carlo with Gaussian shocks (float): mean/RMSE/coverage/Pneg.

    Error draw: e_l = sum over monomials coeff * prod N(0,1) shocks, so
    the factor spec gives the paper's u_i v_f + c_f x + eps form with
    Gaussian u, v, c, eps."""
    import random
    rng = random.Random(seed)
    k, monos = spec
    fmonos = [[(tuple(sorted(vs)), float(c)) for vs, c in m.items()]
              for m in monos]
    d, n = design, design.n
    M = [[float(v) for v in row] for row in d.M]
    om = [float(v) for v in d.omega]
    names = ["minque", "naive", "cgm", "diag", "dof", "bad", "rowcl"]
    acc = {nm: {"mean": 0.0, "sq": 0.0, "neg": 0, "cov": 0} for nm in names}
    # true V from monomial algebra
    V = moments_float(design, fest, spec)["V"]
    row_groups = {}
    col_groups = {}
    for idx, (i, f) in enumerate(d.obs):
        row_groups.setdefault(i, []).append(idx)
        col_groups.setdefault(f, []).append(idx)
    scale = n / (n - d.rank) if n > d.rank else 1.0
    for _ in range(draws):
        s = [rng.gauss(0.0, 1.0) for _ in range(k)]
        e = []
        for terms in fmonos:
            val = 0.0
            for vs, c in terms:
                prod = c
                for v in vs:
                    prod *= s[v]
                val += prod
            e.append(val)
        ehat = [sum(M[i][j] * e[j] for j in range(n)) for i in range(n)]
        t = sum(om[i] * e[i] for i in range(n))
        scores = [om[i] * ehat[i] for i in range(n)]
        naive = sum(w * ehat[a] * ehat[b]
                    for w, (a, b) in zip(fest.q_naive, fest.pairs))
        vals = {
            "minque": sum(w * ehat[a] * ehat[b]
                          for w, (a, b) in zip(fest.q_minque, fest.pairs)),
            "naive": naive,
            "cgm": (sum(sum(scores[i] for i in g) ** 2
                        for g in row_groups.values())
                    + sum(sum(scores[i] for i in g) ** 2
                          for g in col_groups.values())
                    - sum(v * v for v in scores)),
            "diag": sum(w * ehat[a] * ehat[a]
                        for w, (a, _) in zip(fest.q_diag, fest.diag_pairs)),
            "dof": scale * naive,
            "bad": t * t,
            "rowcl": sum(sum(scores[i] for i in g) ** 2
                         for g in row_groups.values()),
        }
        for nm, v in vals.items():
            a = acc[nm]
            a["mean"] += v / draws
            a["sq"] += (v - V) ** 2 / draws
            if v < 0:
                a["neg"] += 1
            if t * t <= z * z * max(v, 0.0):
                a["cov"] += 1
    return {"V": V, "draws": draws,
            **{nm: {"mean": a["mean"], "bias_ratio": a["mean"] / V,
                    "rmse_ratio": math.sqrt(a["sq"]) / V,
                    "p_neg": a["neg"] / draws,
                    "coverage": a["cov"] / draws}
               for nm, a in acc.items()}}

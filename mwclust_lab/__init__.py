"""mwclust-lab: exact multi-way clustering variance estimation."""
from .core import (  # noqa: F401
    Design, Estimators, FloatEstimators, balanced, sparse_panel, ring_panel,
    x_checker, x_alternating, x_row_treated, x_sparse,
    minque_weights, g_matrix, omega_matrix, cg_minque, estimator_matrices,
    dist_iid, dist_row_col_idio, dist_factor, covariance,
    spec_iid, spec_row_col_idio, spec_factor,
    exact_moments, moments_exact, moments_float, coverage_exact,
    mc_gaussian, analytic_mean, diagnostics,
)

__version__ = "0.1.0"

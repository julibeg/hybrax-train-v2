"""Comprehensive tests for data_utils.adaptive_grid.

Covers:
- Grid invariants (endpoints included, strictly monotonic)
- Accuracy: max interpolation error < atol at dense test points
- Efficiency: smooth functions use fewer points than rapidly varying ones
- Edge cases: linear/constant functions, max_depth=0
- Integration: scipy BSpline → adaptive_grid → dfx.LinearInterpolation ≈ spline
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import diffrax as dfx  # noqa: E402
from scipy.interpolate import make_interp_spline  # noqa: E402

jax.config.update("jax_enable_x64", True)

from data_utils import adaptive_grid  # noqa: E402


# ---------------------------------------------------------------------------
# Helper: measure actual max interpolation error at dense test points
# ---------------------------------------------------------------------------

def _max_interp_error_scalar(f, ts, ys, n_check=2000):
    """Max |linear_interp - f(t)| at n_check interior test points."""
    assert ys.ndim == 1
    t_test = np.linspace(ts[0], ts[-1], n_check + 2)[1:-1]
    y_hat = np.interp(t_test, ts, ys)
    y_true = np.array([f(t) for t in t_test])
    return np.max(np.abs(y_hat - y_true))


def _max_interp_error_vector(f, ts, ys, n_check=2000):
    """Max component-wise |linear_interp - f(t)| at n_check interior test points."""
    assert ys.ndim == 2
    t_test = np.linspace(ts[0], ts[-1], n_check + 2)[1:-1]
    d = ys.shape[1]
    y_hat = np.column_stack([np.interp(t_test, ts, ys[:, k]) for k in range(d)])
    y_true = np.array([np.atleast_1d(f(t)) for t in t_test])
    return np.max(np.abs(y_hat - y_true))


def _max_interp_error_dfx(f, ts, ys, n_check=2000):
    """Same check but using dfx.LinearInterpolation (the actual runtime evaluator)."""
    interp = dfx.LinearInterpolation(ts=jnp.array(ts), ys=jnp.array(ys))
    t_test = np.linspace(ts[0], ts[-1], n_check + 2)[1:-1]
    y_hat = np.array([np.array(interp.evaluate(jnp.float64(t))) for t in t_test])
    y_true = np.array([np.atleast_1d(f(t)) for t in t_test])
    return np.max(np.abs(y_hat - y_true))


# ---------------------------------------------------------------------------
# 1. Grid invariants
# ---------------------------------------------------------------------------

class TestGridInvariants:
    def test_endpoints_always_included(self):
        ts, ys = adaptive_grid(np.sin, 0.0, 2 * np.pi)
        assert ts[0] == pytest.approx(0.0)
        assert ts[-1] == pytest.approx(2 * np.pi)

    def test_grid_strictly_monotonic(self):
        ts, _ = adaptive_grid(np.sin, 0.0, 2 * np.pi)
        assert np.all(np.diff(ts) > 0), "ts must be strictly increasing"

    def test_ys_shape_scalar(self):
        ts, ys = adaptive_grid(np.sin, 0.0, 1.0)
        assert ys.shape == ts.shape

    def test_ys_shape_vector(self):
        def f(t):
            return np.array([np.sin(t), np.cos(t), t ** 2])
        ts, ys = adaptive_grid(f, 0.0, 1.0)
        assert ys.shape == (len(ts), 3)

    def test_at_least_two_points(self):
        """Even a trivially flat function returns both endpoints."""
        ts, _ = adaptive_grid(lambda t: 0.0, 0.5, 1.5)
        assert len(ts) >= 2


# ---------------------------------------------------------------------------
# 2. Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_linear_function_uses_two_points(self):
        """Linear f has zero midpoint error → no refinement ever needed."""
        def f(t):
            return 3.0 * t + 1.0
        ts, ys = adaptive_grid(f, 0.0, 10.0, atol=1e-6)
        assert len(ts) == 2
        np.testing.assert_allclose(ys, [f(0.0), f(10.0)])

    def test_constant_function_uses_two_points(self):
        def f(t):
            return 42.0
        ts, _ = adaptive_grid(f, 0.0, 5.0, atol=1e-8)
        assert len(ts) == 2

    def test_max_depth_zero_gives_two_points(self):
        """At max_depth=0, no refinement is performed regardless of accuracy."""
        ts, _ = adaptive_grid(np.sin, 0.0, np.pi, atol=1e-10, max_depth=0)
        assert len(ts) == 2

    def test_max_depth_limits_grid_size(self):
        """Grid cannot exceed 2**max_depth + 1 points."""
        max_depth = 4
        def f(t):
            return np.sin(100 * t)
        ts, _ = adaptive_grid(f, 0.0, 1.0, atol=1e-12, max_depth=max_depth)
        assert len(ts) <= 2 ** max_depth + 1

    def test_very_loose_atol_gives_two_points(self):
        """atol larger than any possible error → only the two endpoints."""
        ts, _ = adaptive_grid(np.sin, 0.0, np.pi, atol=1e6)
        assert len(ts) == 2


# ---------------------------------------------------------------------------
# 3. Accuracy: max error < atol at dense check points
# ---------------------------------------------------------------------------

class TestAccuracy:
    @pytest.mark.parametrize("atol", [1e-1, 1e-2, 1e-3, 1e-4])
    def test_quadratic_error_within_atol(self, atol):
        def f(t):
            return t ** 2
        ts, ys = adaptive_grid(f, 0.0, 5.0, atol=atol)
        err = _max_interp_error_scalar(f, ts, ys)
        assert err < atol, f"max error {err:.2e} exceeds atol {atol:.2e}"

    @pytest.mark.parametrize("atol", [1e-1, 1e-2, 1e-3])
    def test_sine_error_within_atol(self, atol):
        def f(t):
            return np.sin(2 * np.pi * t)
        ts, ys = adaptive_grid(f, 0.0, 1.0, atol=atol)
        err = _max_interp_error_scalar(f, ts, ys)
        assert err < atol, f"max error {err:.2e} exceeds atol {atol:.2e}"

    @pytest.mark.parametrize("atol", [1e-1, 1e-2, 1e-3])
    def test_cubic_error_within_atol(self, atol):
        def f(t):
            return t ** 3 - 2 * t ** 2 + t
        ts, ys = adaptive_grid(f, 0.0, 3.0, atol=atol)
        err = _max_interp_error_scalar(f, ts, ys)
        assert err < atol, f"max error {err:.2e} exceeds atol {atol:.2e}"

    @pytest.mark.parametrize("atol", [1e-1, 1e-2, 1e-3])
    def test_vector_valued_error_within_atol(self, atol):
        """All output components must satisfy the tolerance."""
        # Deliberately mix slow and fast components to stress the vector case
        def f(t):
            return np.array([np.sin(2 * np.pi * t),
                             np.cos(4 * np.pi * t),
                             t ** 2])
        ts, ys = adaptive_grid(f, 0.0, 1.0, atol=atol)
        err = _max_interp_error_vector(f, ts, ys)
        assert err < atol, f"max vector error {err:.2e} exceeds atol {atol:.2e}"

    @pytest.mark.parametrize("atol", [1e-2, 1e-3])
    def test_dfx_linear_interp_matches_atol(self, atol):
        """dfx.LinearInterpolation (the runtime evaluator) must also satisfy atol."""
        def f(t):
            return np.array([np.sin(2 * np.pi * t), t ** 2 - t])
        ts, ys = adaptive_grid(f, 0.0, 1.0, atol=atol)
        err = _max_interp_error_dfx(f, ts, ys)
        assert err < atol, f"dfx interp error {err:.2e} exceeds atol {atol:.2e}"

    def test_rapidly_varying_region_captured(self):
        """A steep sigmoid: the region of rapid change must be well approximated."""
        # Sigmoid-like: tanh(20*(t-0.5)) transitions from -1 to +1 around t=0.5
        def f(t):
            return np.tanh(20.0 * (t - 0.5))
        atol = 1e-2
        ts, ys = adaptive_grid(f, 0.0, 1.0, atol=atol)
        err = _max_interp_error_scalar(f, ts, ys)
        assert err < atol


# ---------------------------------------------------------------------------
# 4. Efficiency: grid density scales with function complexity
# ---------------------------------------------------------------------------

class TestEfficiency:
    def test_tighter_atol_gives_more_points(self):
        def f(t):
            return np.sin(4 * np.pi * t)
        _, ys_coarse = adaptive_grid(f, 0.0, 1.0, atol=1e-2)
        _, ys_fine = adaptive_grid(f, 0.0, 1.0, atol=1e-4)
        assert len(ys_fine) > len(ys_coarse)

    def test_high_freq_gets_more_points_than_low_freq(self):
        """Same atol: rapidly varying function should produce more grid points."""
        def f_slow(t):
            return np.sin(2 * np.pi * t)

        def f_fast(t):
            return np.sin(20 * np.pi * t)

        ts_slow, _ = adaptive_grid(f_slow, 0.0, 1.0, atol=1e-3)
        ts_fast, _ = adaptive_grid(f_fast, 0.0, 1.0, atol=1e-3)
        assert len(ts_fast) > len(ts_slow)

    def test_smooth_function_uses_few_points(self):
        """A gentle cubic over a unit interval should use few points at atol=1e-3."""
        def f(t):
            return t ** 3
        ts, _ = adaptive_grid(f, 0.0, 1.0, atol=1e-3)
        # t^3 on [0,1] has max |f''| = 6, requiring intervals of width ~0.04;
        # a couple dozen points is expected, not thousands.
        assert len(ts) < 100, f"Expected sparse grid, got {len(ts)} points"

    def test_hockeystick_region_gets_higher_knot_density(self):
        """A hockey-stick-like curve should get denser knots near the bend.

        Uses a smooth approximation of a hinge at t=0.5 with broad flat regions.
        We compare *density* (points per unit interval length), not raw counts.
        """

        def f(t):
            # smooth hinge: almost-flat before 0.5, steeper after 0.5
            return 0.05 * t + 0.9 * np.log1p(np.exp(40.0 * (t - 0.5))) / 40.0

        ts, ys = adaptive_grid(f, 0.0, 1.0, atol=7e-4)
        err = _max_interp_error_scalar(f, ts, ys)
        assert err < 7e-4

        ts_np = np.asarray(ts)

        flat_left = (0.05, 0.35)
        bend = (0.45, 0.55)
        flat_right = (0.65, 0.95)

        def _density(interval):
            lo, hi = interval
            count = np.sum((ts_np > lo) & (ts_np < hi))
            return count / (hi - lo)

        density_bend = _density(bend)
        density_flat = 0.5 * (_density(flat_left) + _density(flat_right))

        assert density_bend > 1.8 * density_flat, (
            "Expected much higher knot density near hockey-stick bend; "
            f"got bend={density_bend:.2f}, flat={density_flat:.2f}"
        )


# ---------------------------------------------------------------------------
# 5. Integration with scipy BSpline
# ---------------------------------------------------------------------------

class TestSciPyBSplineIntegration:
    """Build a scipy BSpline, sample it adaptively, verify accuracy via
    dfx.LinearInterpolation (the actual runtime evaluation path)."""

    def _make_spline(self, t_lo, t_hi, n_data=20, seed=42):
        """Fit a cubic BSpline to random-ish data."""
        rng = np.random.default_rng(seed)
        t_data = np.linspace(t_lo, t_hi, n_data)
        y_data = np.sin(3 * t_data) + 0.3 * rng.standard_normal(n_data)
        return make_interp_spline(t_data, y_data, k=3)

    @pytest.mark.parametrize("atol", [1e-1, 1e-2, 1e-3])
    def test_bspline_dfx_error_within_atol(self, atol):
        """dfx.LinearInterpolation built from adaptive_grid reproduces the spline."""
        spl = self._make_spline(0.0, 10.0)

        def f(t):
            return np.atleast_1d(float(spl(t)))

        ts, ys = adaptive_grid(f, 0.0, 10.0, atol=atol)

        # Verify via dfx (the actual runtime evaluator)
        err = _max_interp_error_dfx(f, ts, ys)
        assert err < atol, f"dfx interp error {err:.2e} exceeds atol {atol:.2e}"

    def test_bspline_grid_is_sparse_for_smooth_spline(self):
        """A smooth spline over 10 time units should not need many points at 1e-3."""
        spl = self._make_spline(0.0, 10.0)

        def f(t):
            return np.atleast_1d(float(spl(t)))

        ts, _ = adaptive_grid(f, 0.0, 10.0, atol=1e-3)
        # Should be well under 4096 (the max for max_depth=12)
        assert len(ts) < 500, f"Unexpectedly dense grid: {len(ts)} points"

    def test_vector_bspline_all_components_within_atol(self):
        """Three independent BSplines as components: all within atol."""
        spl1 = self._make_spline(0.0, 5.0, seed=1)
        spl2 = self._make_spline(0.0, 5.0, seed=2)
        spl3 = self._make_spline(0.0, 5.0, seed=3)

        def f(t):
            return np.array([float(spl1(t)), float(spl2(t)), float(spl3(t))])

        atol = 1e-2
        ts, ys = adaptive_grid(f, 0.0, 5.0, atol=atol)
        err = _max_interp_error_vector(f, ts, ys)
        assert err < atol

    def test_spline_with_high_curvature_region(self):
        """Spline whose curvature is concentrated in a small region."""
        # Fit a spline to data with a sharp dip around t=3
        t_data = np.linspace(0.0, 6.0, 60)
        y_data = np.exp(-10 * (t_data - 3.0) ** 2)  # narrow Gaussian bump
        spl = make_interp_spline(t_data, y_data, k=3)

        def f(t):
            return np.atleast_1d(float(spl(t)))

        atol = 1e-3
        ts, ys = adaptive_grid(f, 0.0, 6.0, atol=atol)
        err = _max_interp_error_dfx(f, ts, ys)
        assert err < atol

        # Points should be concentrated near t=3 (the bump)
        ts_np = np.array(ts)
        density_near_bump = np.sum((ts_np > 2.5) & (ts_np < 3.5))
        density_away = np.sum((ts_np < 1.0) | (ts_np > 5.0))
        assert density_near_bump > density_away, (
            "Expected more points near the high-curvature region"
        )

"""Tests for CtrlLinearInterp / AllCtrlLinearInterp and related helpers.

Critical tests:
1. dfx.LinearInterpolation with duplicate ts gives left-continuous behavior at jumps.
2. _pick_segment selects the correct segment for all side/position combinations.
3. _build_ctrl_grid produces correct duplicate entries at jump boundaries.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
import diffrax as dfx

# Ensure float64 is available for precision tests
jax.config.update("jax_enable_x64", True)


# ===================================================================
# 1. dfx.LinearInterpolation discontinuity test (critical contract)
# ===================================================================


def test_linear_interp_discontinuity_at_duplicate_times():
    """Duplicate ts entries must give left-continuous behavior at jumps.

    This is the foundation of our discontinuity handling. If diffrax changes
    the behavior of LinearInterpolation at duplicate times, this test will
    catch it before it silently corrupts training results.
    """
    ts = jnp.array([0.0, 2.0, 5.0, 5.0, 8.0, 10.0])
    ys = jnp.array([1.0, 2.0, 3.0, 99.0, 4.0, 5.0])
    interp = dfx.LinearInterpolation(ts=ts, ys=ys)

    # At jump time exactly: must return pre-jump value (left-continuous)
    assert float(interp.evaluate(5.0)) == pytest.approx(3.0)

    # Just before jump: approaches pre-jump value
    assert float(interp.evaluate(4.999)) == pytest.approx(3.0, abs=0.01)

    # Just after jump: returns post-jump value
    assert float(interp.evaluate(5.001)) == pytest.approx(99.0, abs=1.0)

    # What ClipStepSizeController actually queries at a jump boundary:
    prev_before = float(jnp.nextafter(jnp.float64(5.0), -jnp.inf))
    next_after2 = float(
        jnp.nextafter(jnp.nextafter(jnp.float64(5.0), jnp.inf), jnp.inf)
    )
    assert float(interp.evaluate(prev_before)) == pytest.approx(3.0, abs=1e-6)
    assert float(interp.evaluate(next_after2)) == pytest.approx(99.0, abs=1e-4)


def test_linear_interp_discontinuity_vector_ys():
    """Same semantics must hold when ys is 2-D (as in CtrlLinearInterp)."""
    ts = jnp.array([0.0, 3.0, 5.0, 5.0, 8.0])
    ys = jnp.array(
        [
            [0.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],   # pre-jump
            [9.0, 8.0, 7.0],   # post-jump
            [9.0, 8.0, 7.0],
        ]
    )
    interp = dfx.LinearInterpolation(ts=ts, ys=ys)

    pre = interp.evaluate(5.0)
    post = interp.evaluate(jnp.nextafter(jnp.float64(5.0), jnp.inf))
    np.testing.assert_allclose(np.array(pre), [0.0, 1.0, 2.0], atol=1e-6)
    # post should be close to [9, 8, 7]
    assert float(post[0]) > 5.0, "Post-jump value should be > pre-jump value"


# ===================================================================
# 2. Segment selection tests
# ===================================================================


from parse_data import _pick_segment, _SegInfo  # noqa: E402
from scipy.interpolate import BSpline  # noqa: E402


def _const_spline(val, t_lo, t_hi):
    """Build a degree-1 BSpline that returns `val` everywhere on [t_lo, t_hi]."""
    knots = np.array([t_lo, t_lo, t_hi, t_hi])
    coeffs = np.array([val, val, 0.0])
    spl = BSpline(knots, coeffs, 1)
    return _SegInfo(spl=spl, spl_d=spl.derivative(), t_lo=t_lo, t_hi=t_hi)


def test_pick_segment_single_segment():
    """Single-segment traces always return the only segment regardless of side."""
    seg = _const_spline(1.0, 0.0, 10.0)
    segs = [seg]
    assert _pick_segment(segs, 5.0, "left") is seg
    assert _pick_segment(segs, 5.0, "right") is seg
    assert _pick_segment(segs, 0.0, "left") is seg
    assert _pick_segment(segs, 10.0, "right") is seg


def test_pick_segment_multi_segment_at_jump():
    """Multi-segment trace: side='left' picks left, side='right' picks right at jump."""
    left_seg = _const_spline(1.0, 0.0, 5.0)
    right_seg = _const_spline(99.0, 5.0, 10.0)
    segs = [left_seg, right_seg]

    # At jump time t=5:
    assert _pick_segment(segs, 5.0, "left") is left_seg
    assert _pick_segment(segs, 5.0, "right") is right_seg


def test_pick_segment_multi_segment_between_jumps():
    """Multi-segment trace: both sides agree between jump times."""
    seg0 = _const_spline(1.0, 0.0, 5.0)
    seg1 = _const_spline(99.0, 5.0, 10.0)
    segs = [seg0, seg1]

    # At t=7 (strictly inside seg1), both sides pick seg1
    assert _pick_segment(segs, 7.0, "left") is seg1
    assert _pick_segment(segs, 7.0, "right") is seg1


def test_pick_segment_three_segments():
    """Three segments with two jumps: correct selection at each boundary."""
    seg0 = _const_spline(1.0, 0.0, 5.0)
    seg1 = _const_spline(50.0, 5.0, 10.0)
    seg2 = _const_spline(99.0, 10.0, 15.0)
    segs = [seg0, seg1, seg2]

    # At jump t=5
    assert _pick_segment(segs, 5.0, "left") is seg0
    assert _pick_segment(segs, 5.0, "right") is seg1

    # At jump t=10
    assert _pick_segment(segs, 10.0, "left") is seg1
    assert _pick_segment(segs, 10.0, "right") is seg2

    # Between jumps
    assert _pick_segment(segs, 7.5, "left") is seg1
    assert _pick_segment(segs, 12.0, "right") is seg2


def test_pick_segment_domain_edges():
    """Correct selection at the very start and end of the experiment domain."""
    seg = _const_spline(42.0, 0.0, 10.0)
    segs = [seg]
    assert _pick_segment(segs, 0.0, "left") is seg
    assert _pick_segment(segs, 10.0, "left") is seg
    assert _pick_segment(segs, 0.0, "right") is seg
    assert _pick_segment(segs, 10.0, "right") is seg


# ===================================================================
# 3. _build_ctrl_grid duplicate entry validation
# ===================================================================


from parse_data import _build_ctrl_grid, _validate_ctrl_grid  # noqa: E402


def _make_trace_segments(val, deriv_val, t_lo, t_hi):
    """Single-segment linear spline with given start value and derivative."""
    knots = np.array([t_lo, t_lo, t_hi, t_hi])
    # For a degree-1 BSpline: coeffs are [value at t_lo, value at t_hi]
    spl = BSpline(knots, np.array([val, val + deriv_val * (t_hi - t_lo)]), 1)
    return [_SegInfo(spl=spl, spl_d=spl.derivative(), t_lo=t_lo, t_hi=t_hi)]


def _make_two_segment_trace(val_left, deriv_left, val_right, deriv_right, t_lo, t_mid, t_hi):
    """Two-segment linear spline with a jump discontinuity at t_mid."""
    def make_seg(val, deriv, lo, hi):
        knots = np.array([lo, lo, hi, hi])
        spl = BSpline(knots, np.array([val, val + deriv * (hi - lo)]), 1)
        return _SegInfo(spl=spl, spl_d=spl.derivative(), t_lo=lo, t_hi=hi)

    return [
        make_seg(val_left, deriv_left, t_lo, t_mid),
        make_seg(val_right, deriv_right, t_mid, t_hi),
    ]


def test_build_ctrl_grid_no_jumps():
    """Single-segment traces: grid has no duplicates, monotonically increasing ts."""
    trace_segments = {
        "BF": _make_trace_segments(1.0, 0.1, 0.0, 10.0),
        "CF": _make_trace_segments(2.0, 0.2, 0.0, 10.0),
        "T": _make_trace_segments(37.0, 0.0, 0.0, 10.0),
        "V": _make_trace_segments(5.0, 0.0, 0.0, 10.0),
    }
    ts, ys, jump_times = _build_ctrl_grid(trace_segments, g_cf=1.0, atol=1e-2)

    assert len(jump_times) == 0
    assert np.all(np.diff(ts) > 0), "ts must be strictly increasing when no jumps"
    assert ys.shape[1] == 3  # [D, Cf_norm, T]


def test_build_ctrl_grid_with_jump():
    """V has a jump at t=5: grid must contain exactly 2 entries at t=5."""
    trace_segments = {
        "BF": _make_trace_segments(1.0, 0.1, 0.0, 10.0),
        "CF": _make_trace_segments(2.0, 0.2, 0.0, 10.0),
        "T": _make_trace_segments(37.0, 0.0, 0.0, 10.0),
        "V": _make_two_segment_trace(5.0, 0.0, 20.0, 0.0, 0.0, 5.0, 10.0),
    }
    ts, ys, jump_times = _build_ctrl_grid(trace_segments, g_cf=1.0, atol=1e-2)

    assert jump_times == [5.0]

    # Exactly 2 entries at t=5
    idxs = np.where(ts == 5.0)[0]
    assert len(idxs) == 2, f"Expected 2 entries at jump time, got {len(idxs)}"
    assert idxs[1] == idxs[0] + 1, "Duplicate entries must be consecutive"

    # Pre- and post-jump values must differ (the discontinuity is captured)
    assert not np.allclose(ys[idxs[0]], ys[idxs[1]]), (
        "Pre- and post-jump values must differ"
    )
    # D = (CF_d + BF_d) / V: after jump V=5→20, D decreases
    pre_D = ys[idxs[0], 0]
    post_D = ys[idxs[1], 0]
    assert post_D < pre_D, f"D should decrease after V jump: pre={pre_D}, post={post_D}"

    # Validate passes without error
    _validate_ctrl_grid(ts, ys, jump_times)


def test_validate_ctrl_grid_missing_duplicate_raises():
    """_validate_ctrl_grid must raise if a jump time has no duplicate."""
    ts = np.array([0.0, 1.0, 2.0, 3.0])
    ys = np.zeros((4, 3))
    with pytest.raises(ValueError, match="not duplicated"):
        _validate_ctrl_grid(ts, ys, jump_times=[2.0])

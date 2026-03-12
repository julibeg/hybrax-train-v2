from __future__ import annotations
from abc import ABC, abstractmethod
from math import comb

import numpy as np
from scipy.interpolate import PPoly

from jax import lax
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int
import equinox as eqx
import diffrax as dfx


# ===================================================================
# Evaluation kernels (power basis / Horner)
# ===================================================================


def eval_power_basis(x, breaks, coeffs, n_pieces):
    """
    Evaluate a piecewise cubic in power form at *x* (left-continuous).

    *coeffs* has shape `(n_pieces_padded, 4)` with columns `[a, b, c, d]` so that piece
    *i* is `a + b*(x - breaks[i]) + c*(x - breaks[i])^2 + d*(x - breaks[i])^3`
    """
    i = jnp.searchsorted(breaks, x, side="left") - 1
    i = jnp.clip(i, 0, n_pieces - 1)

    frac = x - breaks[i]
    a, b, c, d = coeffs[i, 0], coeffs[i, 1], coeffs[i, 2], coeffs[i, 3]
    return a + frac * (b + frac * (c + frac * d))


def eval_power_basis_deriv(x, breaks, coeffs, n_pieces):
    """
    Evaluate the first derivative of a piecewise cubic in power form at *x*.

    Given piece coefficients [a, b, c, d] for a + b*h + c*h² + d*h³,
    the derivative is b + 2c*h + 3d*h².
    """
    i = jnp.searchsorted(breaks, x, side="left") - 1
    i = jnp.clip(i, 0, n_pieces - 1)

    frac = x - breaks[i]
    b, c, d = coeffs[i, 1], coeffs[i, 2], coeffs[i, 3]
    return b + frac * (2.0 * c + frac * (3.0 * d))


def eval_power_basis_val_and_deriv(x, breaks, coeffs, n_pieces):
    """
    Evaluate both the value and first derivative in a single searchsorted pass.
    """
    i = jnp.searchsorted(breaks, x, side="left") - 1
    i = jnp.clip(i, 0, n_pieces - 1)

    frac = x - breaks[i]
    a, b, c, d = coeffs[i, 0], coeffs[i, 1], coeffs[i, 2], coeffs[i, 3]
    val = a + frac * (b + frac * (c + frac * d))
    deriv = b + frac * (2.0 * c + frac * (3.0 * d))
    return val, deriv


# ===================================================================
# PPoly conversion helpers
# ===================================================================


def _tck_to_clean_ppoly(tck):
    """
    Convert a (t, c, k) spline to a PPoly with degenerate zero-width pieces removed.

    PPoly.from_spline preserves the repeated endpoint knots from a clamped B-spline as
    zero-width "degenerate" pieces whose coefficients differ from the adjacent real
    piece (they expand the same polynomial around a different base point). Stripping
    them gives a compact, unambiguous representation where every piece has positive
    width and the left boundary of each piece is the correct expansion point.
    """
    pp = PPoly.from_spline(tck)
    real_idx = np.where(np.diff(pp.x) > 0)[0]
    x = np.append(pp.x[real_idx], pp.x[real_idx[-1] + 1])
    c = pp.c[:, real_idx]
    return PPoly(c, x)


# ===================================================================
# Segment endpoint snapping
# ===================================================================


def _snap_ppoly_left_base(pp, new_x0):
    """
    Move `pp.x[0]` to `new_x0`, re-expressing the first piece's coefficients
    around the new base so that the polynomial values are unchanged.
    """
    old_x0 = float(pp.x[0])
    delta = old_x0 - float(new_x0)
    if delta == 0.0:
        return pp

    c = pp.c[:, 0]
    k = c.shape[0] - 1
    a = c[::-1].copy()
    a_new = np.zeros_like(a)
    for j in range(k + 1):
        for p in range(j, k + 1):
            a_new[j] += comb(p, j) * a[p] * ((-delta) ** (p - j))

    c_new = pp.c.copy()
    c_new[:, 0] = a_new[::-1]
    x_new = pp.x.copy()
    x_new[0] = float(new_x0)
    return PPoly(c_new, x_new)


def _snap_trace_segments(trace_splines, jump_times):
    """
    Snap adjacent segment endpoints to the corresponding jump times.

    Returns a list of (t, c, k=3) tuples ready for merging.
    """
    pps = [_tck_to_clean_ppoly(tck) for tck in trace_splines]
    for i, jt in enumerate(jump_times):
        jt = float(jt)

        x = pps[i].x.copy()
        x[-1] = jt
        pps[i] = PPoly(pps[i].c, x)

        pps[i + 1] = _snap_ppoly_left_base(pps[i + 1], jt)

    return [_ppoly_to_cubic_tck(pp) for pp in pps]


def _ppoly_to_cubic_tck(pp):
    """Convert a clean PPoly (degree <= 3) to a clamped cubic B-spline (t, c, k=3)."""
    pc = pp.c
    breaks = pp.x
    n_pieces = pc.shape[1]

    if pc.shape[0] < 4:
        padded = np.zeros((4, n_pieces))
        padded[4 - pc.shape[0] :] = pc
        pc = padded

    new_knots = np.concatenate(
        [
            np.repeat(breaks[0:1], 4),
            np.repeat(breaks[1:-1], 3),
            np.repeat(breaks[-1:], 4),
        ]
    )

    new_coeffs = np.empty(3 * n_pieces + 1)
    for j in range(n_pieces):
        h = breaks[j + 1] - breaks[j]
        a3, a2, a1, a0 = pc[0, j], pc[1, j], pc[2, j], pc[3, j]
        P0 = a0
        P1 = a0 + h * a1 / 3
        P2 = a0 + 2 * h * a1 / 3 + h**2 * a2 / 3
        P3 = a0 + h * a1 + h**2 * a2 + h**3 * a3
        new_coeffs[3 * j] = P0
        new_coeffs[3 * j + 1] = P1
        new_coeffs[3 * j + 2] = P2
        if j == n_pieces - 1:
            new_coeffs[3 * j + 3] = P3

    return new_knots, new_coeffs, 3


# ===================================================================
# Per-trace merge
# ===================================================================


def merge_segments_power(splines):
    """
    Convert and merge per-segment (t, c, k) tuples into power basis.

    Returns (breaks, coeffs) where coeffs has shape `(n_pieces, 4)` with columns
    `[a, b, c, d]`.
    """
    all_breaks = []
    all_coeffs = []

    for idx, tck in enumerate(splines):
        pp = _tck_to_clean_ppoly(tck)
        pc = pp.c
        if pc.shape[0] < 4:
            padded = np.zeros((4, pc.shape[1]))
            padded[4 - pc.shape[0] :] = pc
            pc = padded

        if idx == 0:
            all_breaks.append(pp.x)
        else:
            all_breaks.append(pp.x[1:])

        all_coeffs.append(np.stack([pc[3], pc[2], pc[1], pc[0]], axis=-1))

    breaks = np.concatenate(all_breaks)
    coeffs = np.concatenate(all_coeffs, axis=0)
    return breaks, coeffs


# ===================================================================
# Jump time padding
# ===================================================================


def _pad_jump_ts(per_exp_jumps):
    """Pad per-experiment jump lists with inf to a rectangular jump_ts array."""
    max_jumps = max(1, max((len(j) for j in per_exp_jumps), default=0))
    jump_ts_np = np.full((len(per_exp_jumps), max_jumps), np.inf)
    for i, jumps in enumerate(per_exp_jumps):
        jump_ts_np[i, : len(jumps)] = jumps
    return jnp.asarray(jump_ts_np)


# ===================================================================
# Adaptive grid construction
# ===================================================================


def _adaptive_refine(
    func,
    t_lo,
    t_hi,
    y_lo,
    y_hi,
    atol,
    rtol,
    scales_global,
    scale_floor,
    depth,
    ts_out,
    ys_out,
):
    """Recursive midpoint refinement with scale-robust error checking.

    Checks the linear-interpolation error at three interior probe points (1/3, 1/2, 2/3)
    to avoid being fooled by functions that happen to vanish at the midpoint while still
    deviating substantially elsewhere (e.g. sin over an even number of half-periods).
    The split always occurs at 1/2.

    Error tolerance per trace i: |e_i| <= atol + rtol * scale_i,
    where scale_i = max(|y_lo[i]|, |y_hi[i]|, |y_mid[i]|, |y_p1[i]|, |y_p2[i]|,
        scales_global[i], scale_floor).
    """
    if depth == 0:
        return
    t_mid = 0.5 * (t_lo + t_hi)
    y_mid_true = np.asarray(func(t_mid), dtype=float)
    y_mid_linear = 0.5 * (y_lo + y_hi)
    # Probe at 1/3 and 2/3 to catch symmetric / periodic traps
    t_p1 = (2.0 * t_lo + t_hi) / 3.0
    t_p2 = (t_lo + 2.0 * t_hi) / 3.0
    y_p1_true = np.asarray(func(t_p1), dtype=float)
    y_p2_true = np.asarray(func(t_p2), dtype=float)
    y_p1_linear = (2.0 * y_lo + y_hi) / 3.0
    y_p2_linear = (y_lo + 2.0 * y_hi) / 3.0

    # Errors at each probe
    e_mid = np.abs(y_mid_true - y_mid_linear)
    e_p1 = np.abs(y_p1_true - y_p1_linear)
    e_p2 = np.abs(y_p2_true - y_p2_linear)

    # Determine for relative error; build 2D array of scale candidates (shape:
    # (n_candidates, n_traces)) and take the maximum over the candidates (i.e. get
    # one max per trace)
    target_shape = np.atleast_1d(np.abs(y_lo)).shape
    scale_candidates = np.stack(
        [
            np.broadcast_to(np.atleast_1d(np.abs(y_lo)), target_shape),
            np.broadcast_to(np.atleast_1d(np.abs(y_hi)), target_shape),
            np.broadcast_to(np.atleast_1d(np.abs(y_mid_true)), target_shape),
            np.broadcast_to(np.atleast_1d(np.abs(y_p1_true)), target_shape),
            np.broadcast_to(np.atleast_1d(np.abs(y_p2_true)), target_shape),
            np.broadcast_to(np.atleast_1d(scales_global), target_shape),
            np.broadcast_to(np.atleast_1d(scale_floor), target_shape),
        ],
        axis=0,
    )
    scale = np.max(scale_candidates, axis=0)

    # Per-trace tolerance: atol + rtol * scale
    tol = atol + rtol * scale

    # Refine if any trace exceeds its tolerance
    max_err_ratio = max(
        np.max(e_mid / tol),
        np.max(e_p1 / tol),
        np.max(e_p2 / tol),
    )

    if max_err_ratio <= 1.0:
        return
    _adaptive_refine(
        func,
        t_lo,
        t_mid,
        y_lo,
        y_mid_true,
        atol,
        rtol,
        scales_global,
        scale_floor,
        depth - 1,
        ts_out,
        ys_out,
    )
    ts_out.append(t_mid)
    ys_out.append(y_mid_true)
    _adaptive_refine(
        func,
        t_mid,
        t_hi,
        y_mid_true,
        y_hi,
        atol,
        rtol,
        scales_global,
        scale_floor,
        depth - 1,
        ts_out,
        ys_out,
    )


def adaptive_grid(
    func,
    t_lo: float,
    t_hi: float,
    atol: float = 1e-3,
    rtol: float = 0.0,
    scale_floor: float | None = None,
    max_depth: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 1-D adaptive grid approximating ``func(t)`` as piecewise-linear.

    Uses recursive midpoint refinement: each interval ``[a, b]`` is split at
    its midpoint unless the error of the linear interpolant is below tolerance.
    Recursion stops after ``max_depth`` splits, limiting the finest interval to
    ``(t_hi - t_lo) / 2**max_depth``.

    Error tolerance is scale-robust, supporting both absolute and relative criteria:
    for each trace i, accept if |error_i| <= atol + rtol * scale_i.

    Parameters
    ----------
    func : callable
        Maps a scalar ``float`` to a scalar or 1-D ``np.ndarray``.  Evaluated
        at O(n) points, where n is the number of output grid points.
    t_lo, t_hi : float
        Domain bounds.  Both are always present in the returned ``ts``.
    atol : float
        Absolute tolerance per output trace.
    rtol : float
        Relative tolerance factor. Error check: |e_i| <= atol + rtol * scale_i.
        Default 0.0 (pure absolute tolerance).
    scale_floor : float | None
        Minimum scale used when rtol > 0. If None, defaults to atol / max(1.0, rtol)
        to ensure relative check does not dominate tiny tolerances. Set to 0 for no floor.
    max_depth : int
        Maximum recursion depth. Guards against pathological functions.
        ``max_depth=12`` allows up to ``2**12 = 4096`` intervals.

    Returns
    -------
    ts : np.ndarray, shape (n,)
        Sorted sample points, always including ``t_lo`` and ``t_hi``.
    ys : np.ndarray, shape (n,) or (n, d)
        Function values at the sample points.
    """
    y_lo = np.asarray(func(t_lo), dtype=float)
    y_hi = np.asarray(func(t_hi), dtype=float)

    # Compute global characteristic scale per trace: use max of endpoint magnitudes and
    # optionally midpoint
    scales_global = np.maximum(np.abs(y_lo), np.abs(y_hi))
    if rtol > 0 and y_lo.ndim > 0:
        y_mid_scale = np.abs(np.asarray(func(0.5 * (t_lo + t_hi)), dtype=float))
        scales_global = np.maximum(scales_global, y_mid_scale)

    # Set scale floor if not provided
    if scale_floor is None:
        if rtol > 0:
            scale_floor = atol / max(1.0, rtol)
        else:
            scale_floor = 0.0

    ts_out: list[float] = [t_lo]
    ys_out: list[np.ndarray] = [y_lo]
    _adaptive_refine(
        func,
        t_lo,
        t_hi,
        y_lo,
        y_hi,
        atol,
        rtol,
        scales_global,
        float(scale_floor),
        max_depth,
        ts_out,
        ys_out,
    )
    ts_out.append(t_hi)
    ys_out.append(y_hi)
    return np.array(ts_out), np.array(ys_out)


# ===================================================================
# Validation helper
# ===================================================================


def _collect_k1_interior_knots(trace_splines):
    """Collect interior knots of k=1 segments (slope discontinuities)."""
    k1_knots: set[float] = set()
    for tck in trace_splines:
        if tck[2] == 1:
            pp = _tck_to_clean_ppoly(tck)
            for x in pp.x[1:-1]:
                k1_knots.add(float(x))
    return k1_knots


def _validate_reference_jumps_for_trace(
    trace_splines, reference_jumps_exp, exp_idx, trace_idx
):
    """Validate jump count and bracketing against adjacent segment knot ranges."""
    n_segments = len(trace_splines)
    expected = n_segments - 1
    got = len(reference_jumps_exp)
    if got != expected:
        raise ValueError(
            "reference_jumps length mismatch for "
            f"exp={exp_idx}, trace={trace_idx}: expected {expected}, got {got}"
        )
    for jump_idx in range(expected):
        left_last = float(trace_splines[jump_idx][0][-1])
        right_first = float(trace_splines[jump_idx + 1][0][0])
        jump_t = float(reference_jumps_exp[jump_idx])
        if not (left_last <= jump_t <= right_first):
            raise ValueError(
                "reference_jumps value is outside adjacent segment knot ranges for "
                f"exp={exp_idx}, trace={trace_idx}, jump_idx={jump_idx}: "
                f"jump={jump_t}, left_last={left_last}, right_first={right_first}"
            )


# ===================================================================
# Shared construction helper
# ===================================================================


def _build_padded_spline_arrays(experiments, reference_jumps=None):
    """
    Build padded (n_exp, n_traces, ...) numpy arrays from per-segment splines.

    Returns (breaks_np, coeffs_np, n_pieces_np, break_stride, piece_stride, per_exp_jumps).
    """
    n_exp = len(experiments)
    n_traces = len(experiments[0])

    all_breaks = []
    all_coeffs = []
    all_n_pieces = []
    per_exp_jumps = []

    for exp_idx, exp in enumerate(experiments):
        exp_breaks = []
        exp_coeffs = []
        exp_n_pieces = []
        segment_boundaries: set[float] = set()
        k1_interior_knots: set[float] = set()

        ref_per_exp = reference_jumps[exp_idx] if reference_jumps is not None else None

        for trace_idx, trace_splines in enumerate(exp):
            k1_interior_knots.update(_collect_k1_interior_knots(trace_splines))

            trace_jumps = ref_per_exp[trace_idx] if ref_per_exp is not None else []
            segment_boundaries.update(float(jt) for jt in trace_jumps)

            n_segments = len(trace_splines)
            if trace_jumps and n_segments > 1:
                ref_arr = np.asarray(trace_jumps, dtype=np.float64)
                _validate_reference_jumps_for_trace(
                    trace_splines, ref_arr, exp_idx, trace_idx
                )
                trace_splines = _snap_trace_segments(trace_splines, ref_arr.tolist())

            breaks_arr, coeffs_arr = merge_segments_power(trace_splines)
            exp_breaks.append(breaks_arr)
            exp_coeffs.append(coeffs_arr)
            exp_n_pieces.append(coeffs_arr.shape[0])

        all_breaks.append(exp_breaks)
        all_coeffs.append(exp_coeffs)
        all_n_pieces.append(exp_n_pieces)
        per_exp_jumps.append(sorted(segment_boundaries | k1_interior_knots))

    break_stride = max(len(b) for eb in all_breaks for b in eb)
    piece_stride = break_stride - 1

    breaks_np = np.full((n_exp, n_traces, break_stride), np.inf)
    coeffs_np = np.zeros((n_exp, n_traces, piece_stride, 4))
    n_pieces_np = np.zeros((n_exp, n_traces), dtype=np.int32)

    for exp_idx in range(n_exp):
        for trace_idx in range(n_traces):
            b = all_breaks[exp_idx][trace_idx]
            c = all_coeffs[exp_idx][trace_idx]
            breaks_np[exp_idx, trace_idx, : len(b)] = b
            coeffs_np[exp_idx, trace_idx, : c.shape[0]] = c
            n_pieces_np[exp_idx, trace_idx] = all_n_pieces[exp_idx][trace_idx]

    return breaks_np, coeffs_np, n_pieces_np, break_stride, piece_stride, per_exp_jumps


# ===================================================================
# BSpline control classes
# ===================================================================


class CtrlBSpline(eqx.Module):
    """Per-experiment BSpline control evaluator."""

    breaks: Float[Array, " n_traces break_stride"]
    coeffs: Float[Array, " n_traces piece_stride 4"]
    n_pieces: Int[Array, " n_traces"]
    g_cf: Float[Array, ""]

    def evaluate(self, t) -> Float[Array, "3"]:
        """Evaluate [D, Cf_norm, T] at time t."""
        # Fused eval: single searchsorted per trace gives both value and derivative.
        # Traces are [BF, CF, T, V]; we need derivs for BF,CF and vals for T,V.
        vals, derivs = jax.vmap(
            eval_power_basis_val_and_deriv, in_axes=(None, 0, 0, 0)
        )(t, self.breaks, self.coeffs, self.n_pieces)
        BF_d, CF_d, T_val, V_val = derivs[0], derivs[1], vals[2], vals[3]
        D = (CF_d + BF_d) / V_val
        Cf_norm = CF_d * self.g_cf / V_val
        return jnp.array([D, Cf_norm, T_val])

    def evaluate_deriv(self, t) -> Float[Array, "3"]:
        """Analytic derivative of [D(t), Cf_norm(t), T(t)] w.r.t. t."""
        return jax.jacfwd(self.evaluate)(t)


class AllCtrlBSpline(eqx.Module):
    """All-experiment BSpline control store."""

    breaks: Float[Array, "n_exp n_traces break_stride"]
    coeffs: Float[Array, " n_exp n_traces piece_stride 4"]
    n_pieces: Int[Array, " n_exp n_traces"]
    g_cf: Float[Array, " n_exp"]
    jump_ts: Float[Array, " n_exp max_jumps"]
    break_stride: int = eqx.field(static=True)
    piece_stride: int = eqx.field(static=True)
    experiment_names: tuple[str, ...] = eqx.field(static=True)
    variable_names: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        experiments,
        g_cf_per_exp,
        reference_jumps,
        variable_names,
        experiment_names,
    ):
        breaks_np, coeffs_np, n_pieces_np, break_stride, piece_stride, per_exp_jumps = (
            _build_padded_spline_arrays(experiments, reference_jumps)
        )
        self.breaks = jnp.asarray(breaks_np)
        self.coeffs = jnp.asarray(coeffs_np)
        self.n_pieces = jnp.asarray(n_pieces_np)
        self.g_cf = jnp.asarray(g_cf_per_exp)
        self.jump_ts = _pad_jump_ts(per_exp_jumps)
        self.break_stride = break_stride
        self.piece_stride = piece_stride
        self.experiment_names = tuple(experiment_names)
        self.variable_names = tuple(variable_names)

    def __len__(self) -> int:
        return len(self.experiment_names)

    def get_controls(self, exp_idx) -> CtrlBSpline:
        return CtrlBSpline(
            breaks=self.breaks[exp_idx],
            coeffs=self.coeffs[exp_idx],
            n_pieces=self.n_pieces[exp_idx],
            g_cf=self.g_cf[exp_idx],
        )

    def get_jump_ts(self, exp_idx) -> Float[Array, " max_jumps"]:
        return self.jump_ts[exp_idx]

    def get_exp_index(self, exp_name: str) -> int:
        return self.experiment_names.index(exp_name)


# ===================================================================
# Linear interpolation control classes
# ===================================================================


class CtrlLinearInterp(eqx.Module):
    """Per-experiment pre-evaluated linear interpolation control evaluator."""

    interp: dfx.LinearInterpolation  # ts: (grid_len,), ys: (grid_len, 3)

    def evaluate(self, t) -> Float[Array, "3"]:
        """Evaluate [D, Cf_norm, T] at time t via linear interpolation."""
        return self.interp.evaluate(t)


class AllCtrlLinearInterp(eqx.Module):
    """All-experiment pre-evaluated linear interpolation control store."""

    ts: Float[Array, "n_exp max_grid_len"]
    ys: Float[Array, "n_exp max_grid_len 3"]
    jump_ts: Float[Array, "n_exp max_jumps"]
    experiment_names: tuple[str, ...] = eqx.field(static=True)

    def get_controls(self, exp_idx) -> CtrlLinearInterp:
        return CtrlLinearInterp(
            interp=dfx.LinearInterpolation(ts=self.ts[exp_idx], ys=self.ys[exp_idx])
        )

    def get_jump_ts(self, exp_idx) -> Float[Array, " max_jumps"]:
        return self.jump_ts[exp_idx]

    def get_exp_index(self, exp_name: str) -> int:
        return self.experiment_names.index(exp_name)

    def __len__(self) -> int:
        return len(self.experiment_names)


# ===================================================================
# Power-basis spline control classes
# ===================================================================


class CtrlSplineStore(eqx.Module):
    """Per-experiment power-basis spline control evaluator.

    Holds one experiment's break grid and coefficients sliced from an
    `AllCtrlSplineStore`.  Derives [D, Cf_norm, T] on the fly at each ODE
    evaluation using a single searchsorted over the shared break grid:

        D       = (dBF/dt + dCF/dt) / V(t)
        Cf_norm = dCF/dt * g_cf / V(t)
        T       = T(t)
    """

    breaks: Float[Array, " break_stride"]
    coeffs: Float[Array, "n_traces piece_stride 4"]
    g_cf: Float[Array, ""]
    piece_stride: int = eqx.field(static=True)
    bf_idx: int = eqx.field(static=True)
    cf_idx: int = eqx.field(static=True)
    t_idx: int = eqx.field(static=True)
    v_idx: int = eqx.field(static=True)

    def evaluate(self, t, return_deriv: bool = False):
        """Evaluate [D, Cf_norm, T] at time t.

        A single `searchsorted` is performed over the shared break grid and all
        traces are evaluated in one vectorised Horner pass.

        Parameters
        ----------
        t :
            Query time (scalar).
        return_deriv :
            When `True`, also return the first derivatives of all raw spline
            traces as a second return value.

        Returns
        -------
        control_vals : Array[3]
            Derived control variables [D, Cf_norm, T].
        raw_derivs : Array[n_traces], only when `return_deriv=True`
            First derivatives dTrace/dt for every trace in the store.
        """
        i = jnp.searchsorted(self.breaks, t, side="left") - 1
        i = jnp.clip(i, 0, self.piece_stride - 1)
        frac = t - self.breaks[i]

        a = self.coeffs[:, i, 0]
        b = self.coeffs[:, i, 1]
        c = self.coeffs[:, i, 2]
        d = self.coeffs[:, i, 3]

        vals = a + frac * (b + frac * (c + frac * d))
        derivs = b + frac * (2.0 * c + frac * (3.0 * d))

        BF_d = derivs[self.bf_idx]
        CF_d = derivs[self.cf_idx]
        T_val = vals[self.t_idx]
        V_val = vals[self.v_idx]

        D = (CF_d + BF_d) / V_val
        Cf_norm = CF_d * self.g_cf / V_val
        control_vals = jnp.array([D, Cf_norm, T_val])

        if return_deriv:
            return control_vals, derivs
        return control_vals


class AllCtrlSplineStore(eqx.Module):
    """All-experiment power-basis spline control store.

    Wraps the padded arrays from `SharedBreakPowerBasisStore` and exposes the
    same interface as `AllCtrlLinearInterp`:

        get_controls(exp_idx) -> CtrlSplineStore
        get_jump_ts(exp_idx)  -> Array[max_jumps]
        get_exp_index(name)   -> int
    """

    breaks: Float[Array, "n_exp break_stride"]
    coeffs: Float[Array, "n_exp n_traces piece_stride 4"]
    jump_ts: Float[Array, "n_exp max_jumps"]
    g_cf: Float[Array, " n_exp"]
    experiment_names: tuple[str, ...] = eqx.field(static=True)
    trace_names: tuple[str, ...] = eqx.field(static=True)
    piece_stride: int = eqx.field(static=True)
    bf_idx: int = eqx.field(static=True)
    cf_idx: int = eqx.field(static=True)
    t_idx: int = eqx.field(static=True)
    v_idx: int = eqx.field(static=True)

    def get_controls(self, exp_idx) -> CtrlSplineStore:
        return CtrlSplineStore(
            breaks=self.breaks[exp_idx],
            coeffs=self.coeffs[exp_idx],
            g_cf=self.g_cf[exp_idx],
            piece_stride=self.piece_stride,
            bf_idx=self.bf_idx,
            cf_idx=self.cf_idx,
            t_idx=self.t_idx,
            v_idx=self.v_idx,
        )

    def get_jump_ts(self, exp_idx) -> Float[Array, " max_jumps"]:
        return self.jump_ts[exp_idx]

    def get_exp_index(self, exp_name: str) -> int:
        return self.experiment_names.index(exp_name)

    def __len__(self) -> int:
        return len(self.experiment_names)


# ===================================================================
# State variable spline store
# ===================================================================


class StateSplineStore(eqx.Module):
    """
    Power-basis spline store for per-experiment, per-variable state traces.

    Evaluates raw spline values (not derived control quantities).
    Intended for data augmentation: sample base values from the fitted splines
    and add noise.
    """

    breaks: Float[Array, " n_exp n_vars break_stride"]
    coeffs: Float[Array, " n_exp n_vars piece_stride 4"]
    n_pieces: Int[Array, " n_exp n_vars"]
    break_stride: int = eqx.field(static=True)
    piece_stride: int = eqx.field(static=True)
    experiment_names: tuple[str, ...] = eqx.field(static=True)
    variable_names: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self, experiments, variable_names, experiment_names, reference_jumps=None
    ):
        breaks_np, coeffs_np, n_pieces_np, break_stride, piece_stride, _ = (
            _build_padded_spline_arrays(experiments, reference_jumps)
        )
        self.breaks = jnp.asarray(breaks_np)
        self.coeffs = jnp.asarray(coeffs_np)
        self.n_pieces = jnp.asarray(n_pieces_np)
        self.break_stride = break_stride
        self.piece_stride = piece_stride
        self.experiment_names = tuple(experiment_names)
        self.variable_names = tuple(variable_names)

    def get_exp_index(self, exp_name: str) -> int:
        return self.experiment_names.index(exp_name)

    def eval_one(self, exp_idx, var_idx, t):
        """Evaluate spline for one experiment, one variable, at scalar time t."""
        return eval_power_basis(
            t,
            self.breaks[exp_idx, var_idx],
            self.coeffs[exp_idx, var_idx],
            self.n_pieces[exp_idx, var_idx],
        )

    def eval_many(self, exp_idx, var_idx, ts):
        """Evaluate spline for one experiment, one variable, at array of times ts."""
        return jax.vmap(lambda t: self.eval_one(exp_idx, var_idx, t))(ts)


# ===================================================================
# Scaler classes
# ===================================================================


class Scaler(eqx.Module, ABC):
    """Scaler for model inputs."""

    @abstractmethod
    def __call__(self, x: Float[Array, "..."]) -> Float[Array, "..."]:
        raise NotImplementedError

    @abstractmethod
    def inverse(self, x: Float[Array, "..."]) -> Float[Array, "..."]:
        raise NotImplementedError

    @abstractmethod
    def check_input_size(self, length: int) -> bool:
        """Check that the Scaler can handle `x` with `len(x) == length`."""
        raise NotImplementedError


class NoOpScaler(Scaler):
    """Scaler for model inputs that does nothing."""

    def __call__(self, x: Float[Array, "..."]) -> Float[Array, "..."]:
        return x

    def inverse(self, x: Float[Array, "..."]) -> Float[Array, "..."]:
        return x

    def check_input_size(self, length: int) -> bool:
        return True


class StandardScaler(Scaler):
    """
    Scaler for model inputs that standardizes the input to zero mean and unit variance.
    `means` and `stds` must be 1D arrays of the same length as the expected input. When
    a value in `means` or `stds` is NaN, the corresponding input value is not
    standardized. The pattern of NaNs must be the same for `means` and `stds`.
    """

    means: Float[Array, " variables"]
    stds: Float[Array, " variables"]

    def __init__(
        self, means: Float[Array, " variables"], stds: Float[Array, " variables"]
    ):
        if not (means.shape == stds.shape and means.ndim == 1):
            raise ValueError("`means` and `stds` must have the same shape and be 1D.")
        if (jnp.isnan(means) != jnp.isnan(stds)).any():
            raise ValueError("NaN positions in `means` and `stds` must match.")
        means = jnp.where(jnp.isnan(means), 0, means)
        stds = jnp.where(jnp.isnan(stds), 1, stds)
        self.means = means
        self.stds = stds

    def __call__(self, x: Float[Array, "..."]) -> Float[Array, "..."]:
        """Standardize the input."""
        return (x - lax.stop_gradient(self.means)) / lax.stop_gradient(self.stds)

    def inverse(self, x: Float[Array, "..."]) -> Float[Array, "..."]:
        """Inverse standardization."""
        return x * lax.stop_gradient(self.stds) + lax.stop_gradient(self.means)

    def check_input_size(self, length: int) -> bool:
        return length == len(self.means)

"""Shared-break power-basis spline store.

This module intentionally keeps only the shared-break implementation used in
this project now:
  - SharedBreakPowerBasisStore

Input hierarchy remains:
  experiment -> trace -> segment (scipy tck tuples)
"""

import numpy as np
import jax
import jax.numpy as jnp
from scipy.interpolate import PPoly


SEGMENT_BOUNDARY_TOL = 1e-12


def _segment_sort_key(name):
    if "_" not in name:
        return (name,)
    prefix, suffix = name.rsplit("_", 1)
    if suffix.isdigit():
        return (prefix, int(suffix))
    return (name,)


def _infer_spline_degree(knots, coeffs):
    k = int(len(knots) - len(coeffs) - 1)
    if k < 1:
        raise ValueError(
            f"Invalid spline (len(knots)={len(knots)}, len(coeffs)={len(coeffs)}): "
            f"inferred degree {k}"
        )
    return k


def _load_experiments_and_jumps_from_hdf5(
    file_path,
    *,
    experiments_group="experiments",
    interpolation_group_candidates=("interpolated", "interpolation"),
    jumps_group="detected_jumps",
):
    """Load experiments, jumps, and names from HDF5."""
    import h5py

    experiments = []
    all_jumps = []
    exp_names = []
    trace_names_by_exp = []

    with h5py.File(file_path, "r") as f:
        if experiments_group not in f:
            raise KeyError(f"Missing root group '{experiments_group}' in {file_path}")

        for exp_id in sorted(f[experiments_group].keys()):
            g_exp = f[experiments_group][exp_id]
            exp_names.append(str(exp_id))

            interp_group_name = None
            for candidate in interpolation_group_candidates:
                if candidate in g_exp:
                    interp_group_name = candidate
                    break
            if interp_group_name is None:
                raise KeyError(
                    f"Experiment '{exp_id}' has none of interpolation groups "
                    f"{interpolation_group_candidates}"
                )

            g_interp = g_exp[interp_group_name]
            g_jumps = g_exp[jumps_group] if jumps_group in g_exp else None

            exp_traces = []
            exp_jumps = []
            exp_trace_names = []

            for trace_name in sorted(g_interp.keys()):
                exp_trace_names.append(str(trace_name))
                g_trace = g_interp[trace_name]
                seg_names = sorted(g_trace.keys(), key=_segment_sort_key)

                trace_splines = []
                for seg_name in seg_names:
                    g_seg = g_trace[seg_name]
                    if "knots" not in g_seg or "coeffs" not in g_seg:
                        raise KeyError(
                            f"Missing 'knots'/'coeffs' in {g_seg.name} (file {file_path})"
                        )
                    knots = np.asarray(g_seg["knots"], dtype=float)
                    coeffs = np.asarray(g_seg["coeffs"], dtype=float)
                    k = _infer_spline_degree(knots, coeffs)
                    trace_splines.append((knots, coeffs, k))

                jump_times = np.array([], dtype=float)
                if g_jumps is not None and trace_name in g_jumps:
                    g_jump_trace = g_jumps[trace_name]
                    if "time" in g_jump_trace:
                        jump_times = np.asarray(g_jump_trace["time"], dtype=float)

                exp_traces.append(trace_splines)
                exp_jumps.append(jump_times)

            experiments.append(exp_traces)
            all_jumps.append(exp_jumps)
            trace_names_by_exp.append(exp_trace_names)

    return experiments, all_jumps, exp_names, trace_names_by_exp


def _load_experiment_range_attrs_from_hdf5(
    file_path,
    *,
    experiments_group="experiments",
):
    import h5py

    starts = []
    ends = []
    with h5py.File(file_path, "r") as f:
        if experiments_group not in f:
            raise KeyError(f"Missing root group '{experiments_group}' in {file_path}")
        for exp_id in sorted(f[experiments_group].keys()):
            g_exp = f[experiments_group][exp_id]
            starts.append(float(g_exp.attrs.get("range_start", np.nan)))
            ends.append(float(g_exp.attrs.get("range_end", np.nan)))

    return jnp.asarray(starts), jnp.asarray(ends)


def _default_store_names(experiments):
    exp_names = [f"exp_{i}" for i in range(len(experiments))]
    trace_names_by_exp = [
        [f"trace_{j}" for j in range(len(exp_traces))]
        for exp_traces in experiments
    ]
    return exp_names, trace_names_by_exp


def _collapse_trace_names(trace_names_by_exp):
    if len(trace_names_by_exp) == 0:
        return []
    reference = list(trace_names_by_exp[0])
    for exp_i, trace_names in enumerate(trace_names_by_exp[1:], start=1):
        if list(trace_names) != reference:
            raise ValueError(
                "SharedBreakPowerBasisStore requires identical trace-name order "
                f"across experiments; mismatch at experiment {exp_i}: "
                f"expected {reference}, got {list(trace_names)}"
            )
    return reference


def _rebase_power_coeffs(coeffs, delta):
    a = coeffs[..., 0]
    b = coeffs[..., 1]
    c = coeffs[..., 2]
    d = coeffs[..., 3]

    delta2 = delta * delta
    delta3 = delta2 * delta

    a_new = a + b * delta + c * delta2 + d * delta3
    b_new = b + 2.0 * c * delta + 3.0 * d * delta2
    c_new = c + 3.0 * d * delta
    d_new = d

    return np.stack([a_new, b_new, c_new, d_new], axis=-1)


def _tck_to_power_breaks_coeffs(tck):
    pp = PPoly.from_spline(tck)
    pc = pp.c
    if pc.shape[0] < 4:
        padded = np.zeros((4, pc.shape[1]))
        padded[4 - pc.shape[0] :] = pc
        pc = padded
    breaks = np.asarray(pp.x, dtype=float)
    coeffs = np.stack([pc[3], pc[2], pc[1], pc[0]], axis=-1)
    return breaks, coeffs


def merge_segments_power(splines):
    all_breaks = []
    all_coeffs = []

    for idx, tck in enumerate(splines):
        breaks, coeffs = _tck_to_power_breaks_coeffs(tck)
        if idx == 0:
            all_breaks.append(breaks)
        else:
            all_breaks.append(breaks[1:])
        all_coeffs.append(coeffs)

    return np.concatenate(all_breaks), np.concatenate(all_coeffs, axis=0)


def merge_segments_power_with_jumps(splines, jump_times):
    n_segments = len(splines)
    jumps = np.asarray(jump_times, dtype=float)

    if n_segments <= 1:
        return merge_segments_power(splines)
    if len(jumps) != n_segments - 1:
        raise ValueError(
            f"Jump count mismatch: got {len(jumps)} jump(s) for {n_segments} segment(s); "
            f"expected {n_segments - 1}"
        )

    merged_breaks = []
    merged_coeffs = []

    for seg_i, tck in enumerate(splines):
        breaks, coeffs = _tck_to_power_breaks_coeffs(tck)

        seg_left = jumps[seg_i - 1] if seg_i > 0 else breaks[0]
        seg_right = jumps[seg_i] if seg_i < n_segments - 1 else breaks[-1]

        if seg_left >= seg_right:
            raise ValueError(
                f"Non-positive segment interval after jump clipping for segment {seg_i}: "
                f"left={seg_left:.16g}, right={seg_right:.16g}"
            )

        internal = breaks[
            (breaks > seg_left + SEGMENT_BOUNDARY_TOL)
            & (breaks < seg_right - SEGMENT_BOUNDARY_TOL)
        ]
        seg_breaks = np.concatenate([[seg_left], internal, [seg_right]])

        starts = seg_breaks[:-1]
        piece_idx = np.searchsorted(breaks, starts, side="right") - 1
        piece_idx = np.clip(piece_idx, 0, coeffs.shape[0] - 1)
        delta = starts - breaks[piece_idx]
        seg_coeffs = _rebase_power_coeffs(coeffs[piece_idx], delta)

        if seg_i == 0:
            merged_breaks.append(seg_breaks)
        else:
            merged_breaks.append(seg_breaks[1:])
        merged_coeffs.append(seg_coeffs)

    return np.concatenate(merged_breaks), np.concatenate(merged_coeffs, axis=0)


def _align_trace_power_to_union_breaks(breaks, coeffs, union_breaks):
    breaks = np.asarray(breaks, dtype=float)
    coeffs = np.asarray(coeffs, dtype=float)
    union_breaks = np.asarray(union_breaks, dtype=float)

    if union_breaks.ndim != 1 or union_breaks.shape[0] < 2:
        raise ValueError("union_breaks must be 1D with at least 2 entries")

    n_pieces = breaks.shape[0] - 1
    if n_pieces < 1:
        raise ValueError("Trace must have at least one piece")

    starts = union_breaks[:-1]
    ends = union_breaks[1:]

    piece_idx = np.searchsorted(breaks, starts, side="right") - 1
    piece_idx = np.clip(piece_idx, 0, n_pieces - 1)

    piece_right = breaks[piece_idx + 1]
    inside_domain = (
        starts >= breaks[0] - SEGMENT_BOUNDARY_TOL
    ) & (
        starts < breaks[-1] - SEGMENT_BOUNDARY_TOL
    )
    bad_mask = inside_domain & (ends > piece_right + SEGMENT_BOUNDARY_TOL)
    if np.any(bad_mask):
        bad = np.where(bad_mask)[0][0]
        raise ValueError(
            "Union break interval crosses a trace-local piece boundary at "
            f"interval {bad}: [{starts[bad]:.16g}, {ends[bad]:.16g}] exceeds "
            f"piece end {piece_right[bad]:.16g}"
        )

    selected = coeffs[piece_idx]
    delta = starts - breaks[piece_idx]
    return _rebase_power_coeffs(selected, delta)


def _build_shared_break_power_store_arrays(experiments, jumps=None):
    n_experiments = len(experiments)
    exp_breaks = []
    exp_coeffs = []
    exp_n_traces = []

    for exp_i, exp_traces in enumerate(experiments):
        if len(exp_traces) == 0:
            raise ValueError(f"Experiment {exp_i} has no traces")

        if jumps is None:
            per_trace_power = [merge_segments_power(trace_splines) for trace_splines in exp_traces]
        else:
            exp_jumps = jumps[exp_i]
            if len(exp_jumps) != len(exp_traces):
                raise ValueError(
                    f"Trace count mismatch at experiment {exp_i}: "
                    f"traces={len(exp_traces)} vs jumps={len(exp_jumps)}"
                )
            per_trace_power = [
                merge_segments_power_with_jumps(trace_splines, trace_jumps)
                for trace_splines, trace_jumps in zip(exp_traces, exp_jumps)
            ]

        union_breaks = np.unique(np.concatenate([b for b, _ in per_trace_power]))
        if union_breaks.shape[0] < 2:
            raise ValueError(f"Experiment {exp_i} has fewer than 2 unique breaks")

        aligned = [
            _align_trace_power_to_union_breaks(breaks, coeffs, union_breaks)
            for breaks, coeffs in per_trace_power
        ]
        exp_breaks.append(union_breaks)
        exp_coeffs.append(np.stack(aligned, axis=0))
        exp_n_traces.append(len(exp_traces))

    exp_n_traces_arr = np.asarray(exp_n_traces, dtype=np.int32)
    if not np.all(exp_n_traces_arr == exp_n_traces_arr[0]):
        raise ValueError(
            "SharedBreakPowerBasisStore requires the same number of traces in every "
            f"experiment, got {exp_n_traces}"
        )

    n_traces = int(exp_n_traces_arr[0])
    break_stride = max(b.shape[0] for b in exp_breaks)
    piece_stride = break_stride - 1

    breaks_padded = np.full((n_experiments, break_stride), np.inf)
    coeffs_padded = np.full((n_experiments, n_traces, piece_stride, 4), np.nan)
    n_breaks = np.zeros((n_experiments,), dtype=np.int32)

    for exp_i in range(n_experiments):
        b = exp_breaks[exp_i]
        c = exp_coeffs[exp_i]
        n_b = b.shape[0]
        n_p = n_b - 1

        breaks_padded[exp_i, :n_b] = b
        coeffs_padded[exp_i, :, :n_p, :] = c
        n_breaks[exp_i] = n_b

    return {
        "breaks": jnp.asarray(breaks_padded),
        "coeffs": jnp.asarray(coeffs_padded),
        "n_breaks": jnp.asarray(n_breaks, dtype=jnp.int32),
        "exp_n_traces": jnp.asarray(exp_n_traces_arr, dtype=jnp.int32),
        "exp_t_start": jnp.asarray([b[0] for b in exp_breaks]),
        "exp_t_end": jnp.asarray([b[-1] for b in exp_breaks]),
        "n_experiments": n_experiments,
        "n_traces": n_traces,
        "break_stride": break_stride,
        "piece_stride": piece_stride,
        "n_traces_total": n_experiments * n_traces,
    }


class SharedBreakPowerBasisStore:
    """Power-basis store with one shared break grid per experiment."""

    def __init__(
        self,
        experiments,
        jumps=None,
        *,
        exp_range_start=None,
        exp_range_end=None,
        exp_names=None,
        trace_names=None,
    ):
        info = _build_shared_break_power_store_arrays(experiments, jumps=jumps)

        self.breaks = info["breaks"]
        self.coeffs = info["coeffs"]
        self.n_breaks = info["n_breaks"]
        self.exp_n_traces = info["exp_n_traces"]
        self.exp_t_start = info["exp_t_start"]
        self.exp_t_end = info["exp_t_end"]

        if exp_names is None:
            exp_names, default_trace_names_by_exp = _default_store_names(experiments)
        else:
            _, default_trace_names_by_exp = _default_store_names(experiments)
        self.exp_names = list(exp_names)

        if trace_names is None:
            self.trace_names = _collapse_trace_names(default_trace_names_by_exp)
        else:
            self.trace_names = list(trace_names)

        if exp_range_start is None:
            self.exp_range_start = self.exp_t_start
        else:
            self.exp_range_start = jnp.asarray(exp_range_start)

        if exp_range_end is None:
            self.exp_range_end = self.exp_t_end
        else:
            self.exp_range_end = jnp.asarray(exp_range_end)

        self.n_experiments = info["n_experiments"]
        self.n_traces_total = info["n_traces_total"]
        self.break_stride = info["break_stride"]
        self.n_traces = info["n_traces"]
        self.piece_stride = info["piece_stride"]

    @classmethod
    def from_hdf5(
        cls,
        file_path,
        *,
        experiments_group="experiments",
        interpolation_group_candidates=("interpolated", "interpolation"),
        jumps_group="detected_jumps",
        snap_jumps=True,
    ):
        exp_range_start, exp_range_end = _load_experiment_range_attrs_from_hdf5(
            file_path,
            experiments_group=experiments_group,
        )
        experiments, jumps, exp_names, trace_names_by_exp = _load_experiments_and_jumps_from_hdf5(
            file_path,
            experiments_group=experiments_group,
            interpolation_group_candidates=interpolation_group_candidates,
            jumps_group=jumps_group,
        )
        trace_names = _collapse_trace_names(trace_names_by_exp)

        return cls(
            experiments,
            jumps=jumps if snap_jumps else None,
            exp_range_start=exp_range_start,
            exp_range_end=exp_range_end,
            exp_names=exp_names,
            trace_names=trace_names,
        )

    @classmethod
    def from_segments_and_jumps(
        cls,
        experiments,
        jumps,
        *,
        snap_jumps=True,
    ):
        return cls(experiments, jumps=jumps if snap_jumps else None)

    def evaluate_all_traces(self, exp_idx, t):
        exp_idx_i32 = jnp.int32(exp_idx)
        br = self.breaks[exp_idx_i32]
        n_b = self.n_breaks[exp_idx_i32]
        n_p = n_b - 1

        i = jnp.searchsorted(br, t, side="left") - 1
        i = jnp.clip(i, 0, n_p - 1)

        co_block = self.coeffs[exp_idx_i32]
        piece_coeffs = co_block[:, i, :]
        frac = t - br[i]

        return (
            piece_coeffs[:, 0]
            + frac * (piece_coeffs[:, 1] + frac * (piece_coeffs[:, 2] + frac * piece_coeffs[:, 3]))
        )

    def evaluate(self, exp_idx, trace_idx, t):
        return self.evaluate_all_traces(exp_idx, t)[trace_idx]

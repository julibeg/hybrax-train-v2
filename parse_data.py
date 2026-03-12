import argparse
import logging
import sys
from collections import namedtuple
from typing import Sequence

import jax.numpy as jnp
from etils import epath
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.interpolate as si

import data_utils as du
from splines_store.store import (
    SharedBreakPowerBasisStore,
    _load_experiments_and_jumps_from_hdf5,
)

N_INTERMEDIATE_POINTS = 200
SPLINE_KWARGS = {
    "S": {"s": 10},
    "X": {"s": 10},
    "P": {"s": 10},
    "CF": {"s": 10},
    "BF": {"s": 10},
    "T": {"s": 6},
}

SPLINE_VARS = ("S", "X", "P")


class ParsedData:
    """Container for hybrid-model inputs with optional lazy loading."""

    _metadata: pd.DataFrame | None = None
    _online: pd.DataFrame | None = None
    _offline: pd.DataFrame | None = None
    _splines: dict[str, dict[str, si.BSpline]] | None = None
    hdf5_path: epath.Path | None = None
    components_in_file: set[str] | None = None
    processes: list[str] | None = None

    def __init__(
        self,
        *,
        metadata: pd.DataFrame | None = None,
        online: pd.DataFrame | None = None,
        offline: pd.DataFrame | None = None,
        splines: dict[str, dict[str, si.BSpline]] | None = None,
        hdf5_path: epath.Path | None = None,
        components_in_file: set[str] | None = None,
        processes: list[str] | None = None,
    ):
        self._metadata = metadata
        self._online = online
        self._offline = offline
        self._splines = splines
        self.hdf5_path = hdf5_path
        self.components_in_file = components_in_file
        self.processes = processes

    @classmethod
    def from_csvs(
        cls,
        *,
        online_path: str | epath.Path,
        offline_path: str | epath.Path,
        metadata_path: str | epath.Path,
        compute_splines: bool = True,
        n_linear_points: int = N_INTERMEDIATE_POINTS,
    ) -> "ParsedData":
        """Build `ParsedData` from raw CSV files."""
        metadata = pd.read_csv(epath.Path(metadata_path), index_col="process")
        online = pd.read_csv(epath.Path(online_path))
        # `X` is biomass including product (since inclusion bodies) and `G` is the
        # substrate (glycerol)
        offline = (
            pd.read_csv(epath.Path(offline_path))
            .rename(columns={"G": "S", "X": "XP"})
            .eval("X = XP - P")
        )

        # make sure we got the same processes in all dfs
        processes = list(online["process"].unique())
        assert set(processes) == set(offline["process"].unique())
        assert set(processes) == set(metadata.index)

        splines = None
        if compute_splines:
            splines = cls._fit_offline_splines(offline)

        return cls(
            metadata=metadata,
            online=online,
            offline=offline,
            splines=splines,
            processes=processes,
        )

    @classmethod
    def from_hdf5(cls, path: str | epath.Path) -> "ParsedData":
        """Create a `ParsedData` view backed by an HDF5 file."""

        path = epath.Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File '{path}' does not exist")

        # discover available components
        with h5py.File(str(path), "r") as handle:
            components_in_file = set(handle.keys())
            # load processes if available
            processes = None
            if "processes" in handle:
                processes = cls._read_string_vector(handle["processes"])

        return cls(
            hdf5_path=path, components_in_file=components_in_file, processes=processes
        )

    def write_hdf5(
        self,
        path: str | epath.Path,
        *,
        include: Sequence[str] | None = None,
    ) -> None:
        """Write selected components to an HDF5 file.

        DataFrames (CSV-derived) are written using pandas HDFStore under keys
        `metadata`, `online`, and `offline`. Non-DataFrame components are
        appended using h5py to the same file for compatibility.
        """

        path = epath.Path(path)
        include = tuple(include) if include is not None else None

        def to_write(name: str) -> bool:
            """
            Return True if the component should be written to the file (i.e. it's
            selected -- if any were selected) and it's available. Component names can
            include the leading underscore."""
            # select everything by default
            selected = True
            if include is not None and name not in include:
                selected = False
            available = (
                getattr(self, name) is not None or getattr(self, f"_{name}") is not None
            )

            return selected and available

        with pd.HDFStore(str(path), mode="w") as store:
            for component in ("metadata", "online", "offline"):
                if to_write(component):
                    store.put(component, getattr(self, component), format="fixed")

        # append non-DataFrame components and the components attribute using h5py
        with h5py.File(str(path), "a") as handle:
            if to_write("splines"):
                grp = handle.create_group("splines")
                self._write_splines(grp, self._splines)

            if to_write("processes"):
                self._write_vector(handle, "processes", self.processes)

    @property
    def metadata(self) -> pd.DataFrame | None:
        if self._metadata is None and self._can_load("metadata"):
            self._metadata = self._load_dataframe("metadata")
        return self._metadata

    @property
    def online(self) -> pd.DataFrame | None:
        if self._online is None:
            self._online = self._load_dataframe("online")
        return self._online

    @property
    def offline(self) -> pd.DataFrame | None:
        if self._offline is None:
            self._offline = self._load_dataframe("offline")
        return self._offline

    @property
    def splines(self) -> dict[str, dict[str, si.BSpline]] | None:
        if self._splines is None:
            self._splines = self._load_splines()
        return self._splines

    @staticmethod
    def _fit_offline_splines(
        offline: pd.DataFrame,
    ) -> dict[str, dict[str, si.BSpline]]:
        fitted: dict[str, dict[str, si.BSpline]] = {}
        for proc, group in offline.groupby("process"):
            group = group.sort_values("t")
            fitted_proc: dict[str, si.BSpline] = {}
            for var in SPLINE_VARS:
                tck = si.splrep(group["t"], group[var], **SPLINE_KWARGS[var])
                fitted_proc[var] = si.BSpline(*tck)
            fitted[proc] = fitted_proc
        return fitted

    def _load_dataframe(self, name: str) -> pd.DataFrame | None:
        # read via pandas HDFStore; expect keys like '/metadata'
        with pd.HDFStore(str(self.hdf5_path), mode="r") as store:
            keys = set(store.keys())
            key = f"/{name}"
            if key not in keys:
                return None
            return store.get(key)

    def _load_splines(self) -> dict[str, dict[str, si.BSpline]] | None:
        if not self._can_load("splines"):
            return None
        with h5py.File(str(self.hdf5_path), "r") as handle:
            if "splines" not in handle:
                return None
            grp = handle["splines"]
            result: dict[str, dict[str, si.BSpline]] = {}
            for proc in grp.keys():
                proc_grp = grp[proc]
                result[proc] = {}
                for var in proc_grp.keys():
                    var_grp = proc_grp[var]
                    t = var_grp["t"][:]
                    c = var_grp["c"][:]
                    k = int(var_grp["k"][()])
                    result[proc][var] = si.BSpline(t, c, k)
        return result

    def _can_load(self, name: str) -> bool:
        if self.hdf5_path is not None and name in self.components_in_file:
            return True
        return False

    @staticmethod
    def _write_dataframe(group: h5py.Group, frame: pd.DataFrame) -> None:
        ParsedData._write_vector(group, "columns", frame.columns.to_numpy())
        ParsedData._write_vector(group, "index", frame.index.to_numpy())
        group.create_dataset("values", data=frame.to_numpy())

    @staticmethod
    def _write_splines(
        group: h5py.Group,
        splines: dict[str, dict[str, si.BSpline]],
    ) -> None:
        for proc, vars_map in splines.items():
            proc_grp = group.create_group(proc)
            for var, spline in vars_map.items():
                var_grp = proc_grp.create_group(var)
                t, c, k = spline.tck
                var_grp.create_dataset("t", data=np.asarray(t))
                var_grp.create_dataset("c", data=np.asarray(c))
                var_grp.create_dataset("k", data=np.asarray(k))

    @staticmethod
    def _write_vector(group: h5py.Group, name: str, values) -> None:
        array = np.asarray(values)
        # treat unicode/object arrays as strings and store as bytes with flag
        if array.dtype == object or array.dtype.kind in ("U", "S"):
            array = array.astype("S")
            dataset = group.create_dataset(name, data=array)
            dataset.attrs["is_str"] = True
        else:
            dataset = group.create_dataset(name, data=array)
            dataset.attrs["is_str"] = False

    @staticmethod
    def _read_string_vector(dataset: h5py.Dataset) -> list[str]:
        data = dataset[:]
        if dataset.attrs.get("is_str", False):
            return [item.decode() for item in data]
        return [str(item) for item in data]

    @staticmethod
    def _read_index_vector(dataset: h5py.Dataset) -> np.ndarray:
        data = dataset[:]
        if dataset.attrs.get("is_str", False):
            return np.asarray([item.decode() for item in data])
        return data


def extract_raw_df(
    path: epath.Path | str,
    exp_names: list[str],
    h5_var_names: tuple[str, ...],
    col_names: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """
    Read raw measurements from processed-v1.h5 into a wide DataFrame.

    Reads ``experiments/{exp_name}/raw/{h5_name}/{time,value}`` for each variable,
    outer-joins the per-variable time grids on ``t``, and adds a ``process`` column.
    """
    if col_names is None:
        col_names = h5_var_names
    with h5py.File(str(path), "r") as h5:
        exps_grp = h5["experiments"]
        dfs = []
        for exp_name in exp_names:
            var_dfs = []
            for h5_name, col_name in zip(h5_var_names, col_names):
                t = exps_grp[exp_name]["raw"][h5_name]["time"][()].astype(np.float64)
                v = exps_grp[exp_name]["raw"][h5_name]["value"][()].astype(np.float64)
                var_dfs.append(pd.DataFrame({"t": t, col_name: v}))
            merged = var_dfs[0]
            for df in var_dfs[1:]:
                merged = merged.merge(df, on="t", how="outer")
            merged = merged.sort_values("t")
            merged["process"] = exp_name
            dfs.append(merged)
    return pd.concat(dfs, ignore_index=True)


def load_state_splines_from_hdf5(
    path: epath.Path | str,
    state_var_names: tuple[str, ...],
) -> du.StateSplineStore:
    """Load StateSplineStore from processed-v1.h5 format."""
    with h5py.File(str(path), "r") as h5:
        exps_grp = h5["experiments"]
        exp_names = sorted(exps_grp.keys())
        experiments = []
        for exp_name in exp_names:
            var_grp_exp = exps_grp[exp_name]["interpolation"]
            exp_traces = []
            for var in state_var_names:
                var_grp = var_grp_exp[var]
                k = int(var_grp.attrs["k"])
                segs = [
                    (
                        var_grp[s]["knots"][()].astype(np.float64),
                        var_grp[s]["coeffs"][()].astype(np.float64),
                        k,
                    )
                    for s in sorted(var_grp.keys())
                ]
                exp_traces.append(segs)
            experiments.append(exp_traces)
    return du.StateSplineStore(
        experiments=experiments,
        variable_names=state_var_names,
        experiment_names=tuple(exp_names),
    )


def load_ctrl_bsplines_from_hdf5(
    path: epath.Path | str,
    g_cf_per_exp: dict[str, float],
    ctrl_var_names: tuple[str, ...] = ("BF", "CF", "T", "V"),
) -> du.AllCtrlBSpline:
    """Load AllCtrlBSpline from processed-v1.h5 format."""
    with h5py.File(str(path), "r") as h5:
        exps_grp = h5["experiments"]
        exp_names = sorted(exps_grp.keys())
        experiments = []
        ref_jumps = []
        for exp_name in exp_names:
            exp_grp = exps_grp[exp_name]
            v_jumps = (
                exp_grp["detected_jumps"]["V"]["time"][()].astype(np.float64).tolist()
            )
            exp_traces = []
            for var in ctrl_var_names:
                var_grp = exp_grp["interpolation"][var]
                k = int(var_grp.attrs["k"])
                segs = [
                    (
                        var_grp[s]["knots"][()].astype(np.float64),
                        var_grp[s]["coeffs"][()].astype(np.float64),
                        k,
                    )
                    for s in sorted(var_grp.keys())
                ]
                exp_traces.append(segs)
            experiments.append(exp_traces)
            ref_jumps.append([v_jumps] * len(ctrl_var_names))
    g_cf_arr = np.array([g_cf_per_exp[n] for n in exp_names])
    return du.AllCtrlBSpline(
        experiments=experiments,
        g_cf_per_exp=g_cf_arr,
        reference_jumps=ref_jumps,
        variable_names=ctrl_var_names,
        experiment_names=tuple(exp_names),
    )


_SegInfo = namedtuple("_SegInfo", ["spl", "spl_d", "t_lo", "t_hi"])


def _pick_segment(segments, t, side):
    """Select the active segment at time t.

    side='left'  → segment whose domain ends at or after t and starts strictly
                   before t (i.e., t is in its interior or right endpoint).
                   Falls back to the first segment when t == domain start.
    side='right' → segment whose domain starts at or before t and ends strictly
                   after t (i.e., t is in its interior or left endpoint).
                   Falls back to the last segment when t == domain end.

    At a jump boundary shared by two segments [lo, j] and [j, hi]:
      side='left'  → [lo, j]  (t_lo=lo < j, so only this segment qualifies)
      side='right' → [j, hi]  (t_hi=hi > j, so only this segment qualifies)
    """
    if side == "left":
        candidates = [s for s in segments if s.t_lo < t]
        if not candidates:
            # t == domain start: use the first segment
            return min(segments, key=lambda s: s.t_lo)
        return max(candidates, key=lambda s: s.t_lo)
    else:
        candidates = [s for s in segments if s.t_hi > t]
        if not candidates:
            # t == domain end: use the last segment
            return max(segments, key=lambda s: s.t_hi)
        return min(candidates, key=lambda s: s.t_hi)


def _eval_derived_controls(t, trace_segments, g_cf, side="left"):
    """Evaluate [D, Cf_norm, T] at time t using scipy BSplines.

    trace_segments: dict mapping trace name → list of _SegInfo
    side: 'left' or 'right' — controls which segment is used at jump boundaries
    """
    BF = _pick_segment(trace_segments["BF"], t, side)
    CF = _pick_segment(trace_segments["CF"], t, side)
    T = _pick_segment(trace_segments["T"], t, side)
    V = _pick_segment(trace_segments["V"], t, side)

    BF_d = float(BF.spl_d(t))
    CF_d = float(CF.spl_d(t))
    T_val = float(T.spl(t))
    V_val = float(V.spl(t))

    D = (CF_d + BF_d) / V_val
    Cf_norm = CF_d * g_cf / V_val
    return np.array([D, Cf_norm, T_val], dtype=np.float64)


def _build_ctrl_grid(trace_segments, g_cf, atol=1e-3, max_depth=12):
    """Build an adaptive evaluation grid for one experiment.

    Returns (ts_np, ys_np, jump_times) where ts_np/ys_np are numpy arrays
    with duplicate entries at each jump time for left-continuous discontinuities.

    Grid density is determined by ``atol``: intervals are refined until the
    piecewise-linear interpolation error in [D, Cf_norm, T] is below ``atol``
    per component, up to ``2**max_depth`` intervals per segment.
    """
    # Derive jump times from the union of all multi-segment trace boundaries.
    all_jump_times = set()
    for segs in trace_segments.values():
        if len(segs) > 1:
            for seg in segs[:-1]:
                all_jump_times.add(seg.t_hi)
    jump_times = sorted(all_jump_times)

    t_start = min(segs[0].t_lo for segs in trace_segments.values())
    t_end = max(segs[-1].t_hi for segs in trace_segments.values())
    boundaries = [t_start, *jump_times, t_end]

    grid_ts: list[float] = []
    grid_ys: list[np.ndarray] = []
    for i in range(len(boundaries) - 1):
        seg_start, seg_end = boundaries[i], boundaries[i + 1]

        seg_ts, seg_ys = du.adaptive_grid(
            lambda t: _eval_derived_controls(t, trace_segments, g_cf, side="left"),
            seg_start,
            seg_end,
            atol=atol,
            max_depth=max_depth,
        )

        # adaptive_grid always includes both endpoints.  For segments after a
        # jump, seg_ts[0] == prior t_jump (already in grid as post-jump entry)
        # so we skip it to keep exactly two entries at each jump time.
        start_idx = 1 if i > 0 else 0
        grid_ts.extend(seg_ts[start_idx:].tolist())
        grid_ys.extend(seg_ys[start_idx:].tolist())

        if i < len(boundaries) - 2:
            t_jump = boundaries[i + 1]
            # seg_ts[-1] == t_jump, already added above as the pre-jump entry
            # (side="left").  Append the post-jump duplicate (side="right").
            grid_ts.append(t_jump)
            grid_ys.append(
                _eval_derived_controls(t_jump, trace_segments, g_cf, side="right")
            )

    return np.array(grid_ts), np.array(grid_ys), jump_times


def _validate_ctrl_grid(ts, ys, jump_times):
    """Assert duplicate entries at each jump and warn if values nearly identical."""
    for jt in jump_times:
        idxs = np.where(ts == jt)[0]
        if len(idxs) < 2:
            raise ValueError(
                f"Jump time {jt} not duplicated in grid (found {len(idxs)} entries)"
            )
        for k in range(len(idxs) - 1):
            if idxs[k + 1] != idxs[k] + 1:
                raise ValueError(
                    f"Jump time {jt} duplicates are not consecutive (indices {idxs})"
                )
        if np.allclose(ys[idxs[0]], ys[idxs[-1]], atol=1e-10):
            logging.warning(
                f"Jump at t={jt}: pre/post values nearly identical; "
                "discontinuity may be negligible"
            )


def load_ctrl_linear_interps_from_hdf5(
    path,
    g_cf_per_exp: dict[str, float],
    ctrl_var_names: tuple[str, ...] = ("BF", "CF", "T", "V"),
    atol: float = 1e-3,
    max_depth: int = 12,
) -> du.AllCtrlLinearInterp:
    """Load AllCtrlLinearInterp from processed-v1.h5 format.

    Pre-evaluates D, Cf_norm, T onto an adaptive grid using scipy BSplines,
    storing the result as dfx.LinearInterpolation for fast ODE-solve-time
    evaluation.  Discontinuities at jump times are captured as duplicate time
    entries.

    Grid density is controlled by ``atol``: the piecewise-linear approximation
    error in [D, Cf_norm, T] is guaranteed to be below ``atol`` per component
    (up to ``2**max_depth`` intervals per segment between jumps).  Choose
    ``atol`` to be well below the ODE solver's own tolerance.
    """
    with h5py.File(str(path), "r") as h5:
        exps_grp = h5["experiments"]
        exp_names = sorted(exps_grp.keys())
        all_ts = []
        all_ys = []
        all_jump_times_list = []

        for exp_name in exp_names:
            g_cf = float(g_cf_per_exp[exp_name])
            interp_grp = exps_grp[exp_name]["interpolation"]

            trace_segments: dict[str, list] = {}
            for var in ctrl_var_names:
                var_grp = interp_grp[var]
                k = int(var_grp.attrs["k"])
                segs = []
                for seg_name in sorted(var_grp.keys()):
                    knots = var_grp[seg_name]["knots"][()].astype(np.float64)
                    coeffs = var_grp[seg_name]["coeffs"][()].astype(np.float64)
                    spl = si.BSpline(knots, coeffs, k)
                    segs.append(
                        _SegInfo(
                            spl=spl,
                            spl_d=spl.derivative(),
                            t_lo=float(knots[0]),
                            t_hi=float(knots[-1]),
                        )
                    )
                trace_segments[var] = segs

            ts_exp, ys_exp, jump_times_exp = _build_ctrl_grid(
                trace_segments, g_cf, atol=atol, max_depth=max_depth
            )
            _validate_ctrl_grid(ts_exp, ys_exp, jump_times_exp)
            all_ts.append(ts_exp)
            all_ys.append(ys_exp)
            all_jump_times_list.append(jump_times_exp)

    grid_sizes = {name: len(ts) for name, ts in zip(exp_names, all_ts)}
    max_grid_len = max(grid_sizes.values())
    logging.info(
        "ctrl grid sizes: %s | max_grid_len=%d",
        ", ".join(f"{k}={v}" for k, v in sorted(grid_sizes.items())),
        max_grid_len,
    )
    print(
        f"[ctrl grids] max_grid_len={max_grid_len} | "
        + " ".join(f"{k}={v}" for k, v in sorted(grid_sizes.items())),
        flush=True,
    )
    n_exp = len(exp_names)
    ts_padded = np.zeros((n_exp, max_grid_len))
    ys_padded = np.zeros((n_exp, max_grid_len, 3))

    for i, (ts_exp, ys_exp) in enumerate(zip(all_ts, all_ys)):
        n = len(ts_exp)
        ts_padded[i, :n] = ts_exp
        ys_padded[i, :n] = ys_exp
        if n < max_grid_len:
            pad = max_grid_len - n
            # Padding points are never queried by the solver; use a small fixed
            # step to keep ts strictly increasing beyond the integration domain.
            ts_padded[i, n:] = ts_exp[-1] + np.arange(1, pad + 1) * 1e-3
            ys_padded[i, n:] = ys_exp[-1]

    jump_ts = du._pad_jump_ts(all_jump_times_list)

    return du.AllCtrlLinearInterp(
        ts=jnp.asarray(ts_padded),
        ys=jnp.asarray(ys_padded),
        jump_ts=jump_ts,
        experiment_names=tuple(exp_names),
    )


def load_ctrl_splines_from_hdf5(
    path,
    g_cf_per_exp: dict[str, float],
) -> du.AllCtrlSplineStore:
    """Load AllCtrlSplineStore from a SharedBreakPowerBasisStore HDF5 file.

    Derives [D, Cf_norm, T] on the fly at ODE solve time using power-basis
    cubic splines.  No pre-evaluated adaptive grid is needed — the spline
    representation is exact up to floating-point precision.

        D       = (dBF/dt + dCF/dt) / V(t)
        Cf_norm = dCF/dt * g_cf / V(t)
        T       = T(t)

    Jump discontinuities in the controls are represented as piece boundaries
    in the shared break grid (via `merge_segments_power_with_jumps`).
    """
    store = SharedBreakPowerBasisStore.from_hdf5(str(path))

    # Collect per-experiment jump times (union across all traces) for the ODE
    # step-size controller.
    _, all_jumps, _, _ = _load_experiments_and_jumps_from_hdf5(str(path))
    per_exp_jump_times = []
    for exp_jumps in all_jumps:
        times: set[float] = set()
        for trace_jumps in exp_jumps:
            times.update(float(x) for x in trace_jumps)
        per_exp_jump_times.append(sorted(times))
    jump_ts = du._pad_jump_ts(per_exp_jump_times)

    g_cf = jnp.array([g_cf_per_exp[name] for name in store.exp_names])

    trace_names = tuple(store.trace_names)
    required = ("BF", "CF", "T", "V")
    for name in required:
        if name not in trace_names:
            raise ValueError(
                f"Required trace '{name}' not found in store traces {trace_names}"
            )
    bf_idx = trace_names.index("BF")
    cf_idx = trace_names.index("CF")
    t_idx = trace_names.index("T")
    v_idx = trace_names.index("V")

    print(
        f"[ctrl spline store] n_exp={store.n_experiments} n_traces={store.n_traces} "
        f"break_stride={store.break_stride} piece_stride={store.piece_stride} | "
        f"trace indices: BF={bf_idx} CF={cf_idx} T={t_idx} V={v_idx}",
        flush=True,
    )

    return du.AllCtrlSplineStore(
        breaks=store.breaks,
        coeffs=store.coeffs,
        jump_ts=jump_ts,
        g_cf=g_cf,
        experiment_names=tuple(store.exp_names),
        trace_names=trace_names,
        piece_stride=store.piece_stride,
        bf_idx=bf_idx,
        cf_idx=cf_idx,
        t_idx=t_idx,
        v_idx=v_idx,
    )


def plot_splines(data: ParsedData, path: epath.Path):
    procs = list(data.splines.keys())
    n_processes = len(procs)
    n_vars = len(SPLINE_VARS)
    fig, axes = plt.subplots(
        n_processes, n_vars, figsize=(4 * n_vars, 2.8 * n_processes)
    )
    if n_processes == 1:
        axes = axes.reshape(1, -1)
    if n_vars == 1:
        axes = axes.reshape(-1, 1)

    data_color = "#F24236"
    spline_color = "#2E86AB"

    for i, proc in enumerate(procs):
        sub_off = data.offline.query(f"process == '{proc}'").sort_values("t")
        t_min = float(sub_off["t"].min())
        t_max = float(sub_off["t"].max())
        t_smooth = np.linspace(t_min, t_max, 200)

        for j, var in enumerate(SPLINE_VARS):
            ax = axes[i, j]

            spline = data.splines[proc][var]
            ax.plot(
                t_smooth,
                spline(t_smooth),
                color=spline_color,
                linewidth=2,
                label="spline",
                zorder=2,
            )

            # original measured data points
            mask = ~np.isnan(sub_off[var].to_numpy())
            ax.scatter(
                sub_off["t"].to_numpy()[mask],
                sub_off[var].to_numpy()[mask],
                s=20,
                color=data_color,
                alpha=0.7,
                label="data",
                zorder=4,
            )

            if i == 0:
                ax.set_title(var, fontsize=11)
            if j == 0:
                ax.set_ylabel(proc, fontsize=10)
            if i == n_processes - 1:
                ax.set_xlabel("t")
            ax.grid(True, alpha=0.3)
            ax.set_xlim(t_min, t_max)

            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(str(path), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="parse data and write to hdf5")
    parser.add_argument(
        "input_dir",
        type=epath.Path,
        help="input directory containing CSV files",
    )
    parser.add_argument(
        "-o",
        "--outdir",
        required=True,
        type=epath.Path,
        help="output directory",
    )
    args = parser.parse_args()

    data = ParsedData.from_csvs(
        online_path=args.input_dir / "online.csv",
        offline_path=args.input_dir / "offline.csv",
        metadata_path=args.input_dir / "constants.csv",
    )

    out_dir = epath.Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_data_path = out_dir / "data.h5"
    splines_plot_path = out_dir / "splines.png"

    data.write_hdf5(save_data_path)

    loaded = ParsedData.from_hdf5(save_data_path)
    sys.stderr.write(f"wrote test data to '{save_data_path}'\n")

    # plot original data vs spline interpolations per process/variable (G, Xr, P)
    plot_splines(data, splines_plot_path)
    sys.stderr.write(f"wrote spline plot to '{splines_plot_path}'\n")

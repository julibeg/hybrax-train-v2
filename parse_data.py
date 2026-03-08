import argparse
import sys
from typing import Sequence

import jax
import jax.numpy as jnp

from etils import epath
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.interpolate as si

import data_utils as du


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
    _linear_controls: du.AllCtrlLinInterp | None = None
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
        linear_controls: du.AllCtrlLinInterp | None = None,
        splines: dict[str, dict[str, si.BSpline]] | None = None,
        hdf5_path: epath.Path | None = None,
        components_in_file: set[str] | None = None,
        processes: list[str] | None = None,
    ):
        self._metadata = metadata
        self._online = online
        self._offline = offline
        self._linear_controls = linear_controls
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
        compute_linear_controls: bool = True,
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

        linear_controls = None
        if compute_linear_controls:
            linear_controls = build_linear_controls_from_online(
                online=online,
                metadata=metadata,
                n_points=n_linear_points,
            )

        splines = None
        if compute_splines:
            splines = cls._fit_offline_splines(offline)

        return cls(
            metadata=metadata,
            online=online,
            offline=offline,
            linear_controls=linear_controls,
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
            if to_write("linear_controls"):
                grp = handle.create_group("linear_controls")
                self._write_linear_controls(grp, self._linear_controls)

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
    def linear_controls(self) -> du.AllCtrlLinInterp | None:
        if self._linear_controls is None:
            self._linear_controls = self._load_linear_controls()
        return self._linear_controls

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

    def _load_linear_controls(self) -> du.AllCtrlLinInterp | None:
        if not self._can_load("linear_controls"):
            return None
        with h5py.File(str(self.hdf5_path), "r") as handle:
            if "linear_controls" not in handle:
                return None
            grp = handle["linear_controls"]
            experiment_names = self._read_string_vector(grp["experiment_names"])
            variable_names = self._read_string_vector(grp["variable_names"])
            interps = []
            for name in experiment_names:
                sub = grp[name]
                ts = jnp.asarray(sub["ts"][:])
                ys = jnp.asarray(sub["ys"][:])
                step_ts = jnp.asarray(sub["step_ts"][:]) if "step_ts" in sub else None
                interps.append(
                    du.CtrlLinInterp(
                        ts=ts,
                        ys=ys,
                        variable_names=variable_names,
                        step_ts=step_ts,
                    )
                )
        return du.AllCtrlLinInterp(
            all_ctrl_interps=interps, experiment_names=experiment_names
        )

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
    def _write_linear_controls(
        group: h5py.Group, controls: du.AllCtrlLinInterp
    ) -> None:
        ParsedData._write_vector(group, "experiment_names", controls.experiment_names)
        ParsedData._write_vector(group, "variable_names", controls.variable_names)
        for i, name in enumerate(controls.experiment_names):
            sub = group.create_group(name)
            sub.create_dataset("ts", data=np.asarray(controls._ts[i]))
            sub.create_dataset("ys", data=np.asarray(controls._ys[i]))
            step_ts = controls.get_step_ts(i)
            if step_ts is not None:
                sub.create_dataset("step_ts", data=np.asarray(step_ts))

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


def interpolate_process(
    df: pd.DataFrame, G_CF: float, n_points: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build control traces (D, Cf_norm, T) for a single process from raw online data.

    Returns `ts` and `vals` where `vals.shape == (3, ts.size)`.
    """
    df = df.sort_values("t")
    all_ts = df["t"].to_numpy()
    Vs = df["V"].to_numpy()

    # get time grid for linear interpolation later; this has to include all the points
    # of volume jumps (due to sampling)
    V_step_ts = du.get_step_ts(all_ts, Vs)
    # add uniform time points to fill up to `n_points` (NOTE: we could do something
    # smarter here to find the optimal distribution of points, e.g. RDP)
    interp_ts = np.linspace(all_ts[0], all_ts[-1], n_points - len(V_step_ts))
    interp_ts = np.sort(np.concatenate([interp_ts, V_step_ts]))

    assert len(interp_ts) == n_points

    # we use splines to smooth CF, BF, and T (notably not V because of discontinuities
    # due to sampling; also, V doesn't need smoothing and we can interpolate it
    # linearly)
    CF, BF, T = (
        si.UnivariateSpline(all_ts, df[var], **SPLINE_KWARGS[var])
        for var in ("CF", "BF", "T")
    )
    # get derivatives for D and Cf_norm below
    cf = CF.derivative()
    bf = BF.derivative()

    # linearly interpolate V (we don't need to worry about losing fidelity at jumps
    # since jump times are included in `interp_ts`)
    V = np.interp(interp_ts, all_ts, Vs)

    # interpolate values for the controls (D, Cf_norm, and T)
    T = T(interp_ts)
    D = (cf(interp_ts) + bf(interp_ts)) / V
    Cf_norm = cf(interp_ts) * G_CF / V

    vals = np.stack([D, Cf_norm, T], axis=1)
    return pd.DataFrame(vals, index=interp_ts, columns=["D", "Cf_norm", "T"]), V_step_ts


def build_linear_controls_from_online(
    online: pd.DataFrame, metadata: pd.DataFrame, n_points: int = N_INTERMEDIATE_POINTS
) -> du.AllCtrlLinInterp:
    """
    Construct per-process `LinearControls` from `online.csv` (+ `constants.csv`).

    Also attempts to aggregate into a single `AllLinearControls` when all processes
    share the same time grid.
    """
    exp_names = []
    all_ctrl_interps = []

    for proc, df in online.groupby("process"):
        G_CF = float(metadata.loc[proc, "G_CF"])
        interp_df, V_step_ts = interpolate_process(df, G_CF, n_points)
        # TODO: what if there are no step_ts?
        exp_names.append(proc)
        all_ctrl_interps.append(
            du.CtrlLinInterp(
                ts=jnp.asarray(interp_df.index),
                ys=jnp.asarray(interp_df.values),
                step_ts=jnp.asarray(V_step_ts),
                variable_names=interp_df.columns,
            )
        )

    return du.AllCtrlLinInterp(
        all_ctrl_interps=all_ctrl_interps,
        experiment_names=exp_names,
    )


def plot_interpolated_controls(data: ParsedData, path: epath.Path):
    procs = list(data.online["process"].unique())
    variables = data.linear_controls.variable_names
    n_processes = len(procs)
    n_cols = len(variables) + 1
    fig, axes = plt.subplots(
        n_processes, n_cols, figsize=(4 * n_cols, 2.8 * n_processes)
    )

    scatter_color = "#F24236"
    lines_color = "#2E86AB"

    for i, proc in enumerate(procs):
        ax_V, *ax_vars = axes[i]
        sub_on = data.online.query(f"process == '{proc}'").sort_values("t")
        exp_idx = data.linear_controls.get_exp_index(proc)
        interp = data.linear_controls.get_interp(exp_idx)
        t_min, t_max = float(interp.ts[0]), float(interp.ts[-1])
        t_smooth = np.linspace(t_min, t_max, 200)
        interpolated = pd.DataFrame(jax.vmap(interp.evaluate)(t_smooth), columns=variables)

        ax_V.plot(
            sub_on["t"].to_numpy(),
            sub_on["V"].to_numpy(),
            color=lines_color,
            zorder=2,
        )
        step_ts = data.linear_controls.get_step_ts(exp_idx)
        if step_ts is not None:
            step_ts = step_ts[np.isfinite(step_ts)]
        else:
            step_ts = np.array([])
        subsub = sub_on.set_index("t").reindex(
            step_ts, method="nearest", tolerance=1 / 3600
        )
        assert len(subsub) == len(subsub.dropna())

        ax_V.set_ylabel(proc, fontsize=10)

        ax_V.scatter(
            subsub.index,
            subsub["V"].to_numpy(),
            s=20,
            marker="o",
            color=scatter_color,
            label="jumps",
            zorder=1,
        )

        for ax, var in zip(ax_vars, variables):
            ax.plot(
                t_smooth,
                interpolated[var].to_numpy(),
                color=lines_color,
                label="linear",
                zorder=2,
            )

            if var == "T":
                ax.scatter(
                    sub_on["t"].to_numpy(),
                    sub_on["T"].to_numpy(),
                    s=20,
                    marker="x",
                    color=scatter_color,
                    alpha=0.5,
                    label="data",
                    zorder=1,
                )

            if i == 0:
                ax.set_title(var, fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel("t")
    ax.grid(True, alpha=0.3)

    axes[0, 0].legend(fontsize=9)
    axes[0, -1].legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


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
    controls_plot_path = out_dir / "controls.png"

    data.write_hdf5(save_data_path)

    loaded = ParsedData.from_hdf5(save_data_path)
    sys.stderr.write(f"wrote test data to '{save_data_path}'\n")

    # plot original data vs spline interpolations per process/variable (G, Xr, P)
    plot_splines(data, splines_plot_path)
    sys.stderr.write(f"wrote spline plot to '{splines_plot_path}'\n")

    # plot original data vs linear control interpolations per process/variable
    plot_interpolated_controls(data, controls_plot_path)
    sys.stderr.write(f"wrote controls plot to '{controls_plot_path}'\n")

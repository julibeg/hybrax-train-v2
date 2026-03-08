from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Sequence

from etils import epath
import h5py
import numpy as np
import scipy.interpolate as si

from jax import lax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int
import diffrax as dfx
import equinox as eqx


class CtrlLinInterp(eqx.Module):
    _interp: dfx.LinearInterpolation
    step_ts: Float[Array, " step_ts"] | None
    variable_names: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        ts: Float[Array, " time_points"],
        ys: Float[Array, " time_points ..."],
        variable_names: Sequence[str],
        step_ts: Float[Array, " step_ts"] | None,
    ):
        self._interp = dfx.LinearInterpolation(ts=jnp.asarray(ts), ys=jnp.asarray(ys))
        self.step_ts = step_ts
        self.variable_names = tuple(variable_names)

    def __call__(self, t: float) -> Float[Array, " ..."]:
        return self._interp.evaluate(t)

    def _pad_step_ts(self, pad_to: int) -> Float[Array, " pad_to"]:
        if self.step_ts is None:
            return jnp.full(pad_to, jnp.inf)
        return jnp.pad(
            self.step_ts, (0, pad_to - len(self.step_ts)), constant_values=jnp.inf
        )

    def with_padded_step_ts(self, pad_to: int) -> CtrlLinInterp:
        return self.__class__(
            ts=self._interp.ts,
            ys=self._interp.ys,
            step_ts=self._pad_step_ts(pad_to),
            variable_names=self.variable_names,
        )

    @property
    def ts(self) -> Float[Array, " time_points"]:
        return self._interp.ts

    @property
    def ys(self) -> Float[Array, " time_points ..."]:
        return self._interp.ys


class AllCtrlLinInterp(eqx.Module):
    _ts: Float[Array, " experiments time_points"]
    _ys: Float[Array, " experiments time_points variables"]
    _step_ts: Float[Array, " experiments steps"] | None
    experiment_names: tuple[str] = eqx.field(static=True)
    variable_names: tuple[str] = eqx.field(static=True)

    def __init__(
        self,
        all_ctrl_interps: Sequence[CtrlLinInterp],
        experiment_names: Sequence[str],
    ):
        if not all_ctrl_interps:
            raise ValueError("`all_ctrl_interps` must not be empty")
        if len(all_ctrl_interps) != len(experiment_names):
            raise ValueError("`experiment_names` must match `all_ctrl_interps`")

        first_interp = all_ctrl_interps[0]
        variable_names = first_interp.variable_names
        n_time_points = first_interp.ts.shape[0]
        y_shape = first_interp.ys.shape

        if len(y_shape) > 2:
            raise ValueError("`ys` must have at most 2 dimensions")

        if n_time_points != y_shape[0]:
            raise ValueError("`ts` and `ys` must have the same number of time points")

        # make sure each `CtrlLinInterp` has the same `variable_names` and dimensions
        for interp in all_ctrl_interps:
            if interp.variable_names != variable_names:
                raise ValueError(
                    "All `CtrlLinInterp` objects must have same `variable_names`"
                )
            if interp.ys.shape != y_shape:
                raise ValueError(
                    "All `CtrlLinInterp` objects must have matching `ys` shapes"
                )

        all_ts = []
        all_ys = []
        max_step_ts = 0

        for interp in all_ctrl_interps:
            ts = jnp.atleast_1d(jnp.asarray(interp.ts))
            ys = jnp.atleast_2d(jnp.asarray(interp.ys))

            all_ts.append(ts)
            all_ys.append(ys)
            if interp.step_ts is not None:
                max_step_ts = max(max_step_ts, len(interp.step_ts))

        # stack the arrays
        all_ts = jnp.stack(all_ts, axis=0)
        all_ys = jnp.stack(all_ys, axis=0)
        # `all_step_ts` is right-padded with `jnp.inf`
        if max_step_ts > 0:
            # use numpy here so that we can modify it in-place and then we convert to
            # JAX later
            all_step_ts = np.full((len(all_ctrl_interps), max_step_ts), np.inf)
            for i, interp in enumerate(all_ctrl_interps):
                if interp.step_ts is not None:
                    all_step_ts[i, : len(interp.step_ts)] = interp.step_ts
            all_step_ts = jnp.asarray(all_step_ts)
        else:
            all_step_ts = None

        self._ts = all_ts
        self._ys = all_ys
        self._step_ts = all_step_ts
        self.experiment_names = tuple(experiment_names)
        self.variable_names = tuple(variable_names)

    def __len__(self) -> int:
        return len(self.experiment_names)

    @property
    def shape(self) -> tuple[int, int, int]:
        # (n_experiments, n_time_points, n_variables)
        return self._ts.shape[0], self._ts.shape[1], self._ys.shape[2]

    def get_interp(self, exp_index: Int[Array, ""]) -> dfx.LinearInterpolation:
        return dfx.LinearInterpolation(ts=self._ts[exp_index], ys=self._ys[exp_index])

    def get_step_ts(self, exp_index: Int[Array, ""]) -> Float[Array, " steps"] | None:
        if self._step_ts is None:
            return None
        return self._step_ts[exp_index]

    def get_exp_index(self, exp_name: str) -> int:
        return self.experiment_names.index(exp_name)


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


def get_step_ts(t, y, std_factor=1.0):
    """
    Get the times of large 1st derivatives in `y` (e.g. volume drops due to sampling).
    """
    t = np.asarray(t)
    y = np.asarray(y)

    grad = np.gradient(y, t)

    # mark times with negative gradient larger than `std_factor` standard deviations
    # below the mean of the gradient
    grad_mean = grad.mean()
    grad_std = np.absolute(grad).std()
    mask = np.abs(grad - grad_mean) > grad_std * std_factor
    return t[mask]


def save_offline_bsplines_hdf5(
    fitted_splines: dict[str, dict[str, si.BSpline]],
    path: epath.Path | str,
) -> None:
    """
    Save per-process, per-variable spline parameters to HDF5.

    Each value in `fitted_splines[proc][var]` is a `scipy.interpolate.BSpline`. We store
    `t`, `c`, and `k` datasets.
    """
    path = epath.Path(path)
    if not path.parent.exists():
        raise FileNotFoundError(f"parent directory '{path.parent}' does not exist")

    with h5py.File(str(path), "w") as h5:
        for proc, var_splines in fitted_splines.items():
            grp_proc = h5.create_group(proc)

            for var_name, spline in var_splines.items():
                t, c, k = spline.tck
                grp_var = grp_proc.create_group(var_name)
                grp_var.create_dataset("t", data=np.asarray(t))
                grp_var.create_dataset("c", data=np.asarray(c))
                grp_var.create_dataset("k", data=np.asarray(k))


def load_offline_bsplines_hdf5(
    path: epath.Path | str,
) -> dict[str, dict[str, si.BSpline]]:
    """
    Load per-process, per-variable BSplines from an HDF5 file created by
    `save_offline_univariate_splines_hdf5`.
    """
    path = epath.Path(path)
    splines: dict[str, dict[str, si.BSpline]] = {}

    with h5py.File(str(path), "r") as h5:
        for proc in h5.keys():
            grp_proc = h5[proc]
            splines[proc] = {}
            for var_name in grp_proc.keys():
                grp_var = grp_proc[var_name]
                t = grp_var["t"][()]
                c = grp_var["c"][()]
                k = grp_var["k"][()]
                bspl = si.BSpline(t, c, k)
                splines[proc][var_name] = bspl

    return splines

# %% ###################################################################################
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy

import parse_data

US = scipy.interpolate.UnivariateSpline
acc_integrate = scipy.integrate.cumulative_trapezoid

data = parse_data.ParsedData.from_hdf5("parsed/data.h5")


def mid_points(arr):
    return arr[:-1] + jnp.diff(arr) / 2


# %% ###################################################################################

fig, axes = plt.subplots(6, 2, figsize=(12, 15))

for ax, proc in zip(axes.ravel(), data.processes):
    ax.set_title(proc)

    ctrl = data.linear_controls.get_by_exp_name(proc)

    ts = jnp.linspace(ctrl.ts[0], ctrl.ts[-1], 101)

    X = data.splines[proc]["X"](ts)
    D = jax.vmap(ctrl.evaluate)(ts)[:, 0]

    dX_dt = data.splines[proc]["X"].derivative()(ts)
    dP_dt = data.splines[proc]["P"].derivative()(ts)

    mu = dX_dt / X + D
    qp = dP_dt / X + D

    ax.plot(ts, mu)
    ax.plot(ts, qp)
    ax2 = ax.twinx()
    ax2.plot(ts, D, "g--")
    ax.axhline(0.0, color="k", linestyle="--")

fig.tight_layout()

# %% ###################################################################################
# compare mu's:
# - mu_1: from `dx/(dt*x)+D` (x in concentrations)
# - mu_2: `mu=dX/(dt*X)` (X is total biomass, including decreases from sampling)
# - mu_3: like mu_2, but using V_virt (ignoring sampling) to get the total biomass

fig, axes = plt.subplots(6, 2, figsize=(12, 15))

overall_min = np.inf

for ax, proc in zip(axes.ravel(), data.processes):
    ax.set_title(proc)

    ctrl = data.linear_controls.get_by_exp_name(proc)

    ts = jnp.linspace(ctrl.ts[0], ctrl.ts[-1], 101)

    X = data.splines[proc]["X"](ts)
    D = jax.vmap(ctrl.evaluate)(ts)[:, 0]

    dX_dt = data.splines[proc]["X"].derivative()(ts)
    mu_1 = dX_dt / X + D

    V_interp = jnp.interp(
        ts,
        data.online.query(f"process == '{proc}'")["t"].to_numpy(),
        data.online.query(f"process == '{proc}'")["V"].to_numpy(),
    )

    X_total = X * V_interp
    dX_total_dt = jnp.diff(X_total) / jnp.diff(ts)
    mu_2 = dX_total_dt / mid_points(X_total)

    F = V_interp * D
    V_virt = V_interp[0] + acc_integrate(F, ts, initial=0)
    X_virt = V_virt * X
    dX_virt_dt = jnp.diff(X_virt) / jnp.diff(ts)
    mu_3 = dX_virt_dt / mid_points(X_virt)

    ax.plot(ts, mu_1, "k-", zorder=2)
    ax.plot(mid_points(ts), mu_2, "b+:", zorder=0)
    ax.plot(mid_points(ts), mu_3, "r.-", zorder=1)

    # axis limit shenanigans
    new_min = min(mu_1.min(), mu_3.min())
    new_min -= (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02
    overall_min = min(overall_min, new_min)
    ax.axhline(0.0, color="grey", linestyle=":")

for ax in axes.ravel():
    ax.set_ylim(overall_min, None)

fig.tight_layout()

# %% ###################################################################################
# compare V_virt:
# - V_virt_1: from reactor mass (ignoring negative delta V's)
# - V_virt_2 = V0 + CF + BF
# - V_virt_3: F = D * V; V_virt_3 = V0 + integrate(F)

fig, axes = plt.subplots(6, 2, figsize=(12, 15))

overall_min = np.inf

for ax, proc in zip(axes.ravel(), data.processes):
    ax.set_title(proc)

    proc_df = data.online.query(f"process == '{proc}'")

    t = proc_df["t"].to_numpy()
    V = proc_df["V"].to_numpy()
    dV_dt = jnp.diff(V) / jnp.diff(t)
    mask = dV_dt >= 0
    # mask = jnp.full(len(dV_dt), True)
    dV_dt_pos = dV_dt[mask]
    t_pos = mid_points(t)[mask]

    V_virt_1 = V[0] + acc_integrate(dV_dt_pos, t_pos, initial=0)

    CFBF_spline = US(t, proc_df.eval("CF + BF").to_numpy())
    V_virt_2 = V[0] + CFBF_spline(t_pos) - CFBF_spline(t_pos[0])

    ctrl = data.linear_controls.get_by_exp_name(proc)
    D = jax.vmap(ctrl.evaluate)(t)[:, 0]
    F = V * D
    V_virt_3 = V[0] + acc_integrate(F, t, initial=0)

    ax.plot(t_pos, V_virt_1, "k-")
    ax.plot(t_pos, V_virt_2, "b--")
    ax.plot(t, V_virt_3, "r:")

fig.tight_layout()

# %% ###################################################################################
# compare F


fig, axes = plt.subplots(6, 2, figsize=(12, 15))

overall_min = np.inf

for ax, proc in zip(axes.ravel(), data.processes):
    ax.set_title(proc)

    ctrl = data.linear_controls.get_by_exp_name(proc)
    proc_df = data.online.query(f"process == '{proc}'")

    ts = jnp.linspace(ctrl.ts[0], ctrl.ts[-1], 101)

    X = data.splines[proc]["X"](ts)
    D = jax.vmap(ctrl.evaluate)(ts)[:, 0]

    dX_dt = data.splines[proc]["X"].derivative()(ts)
    mu_1 = dX_dt / X + D

    V_interp = jnp.interp(ts, proc_df["t"].to_numpy(), proc_df["V"].to_numpy())

    X_total = X * V_interp
    dX_total_dt = jnp.diff(X_total) / jnp.diff(ts)
    mu_2 = dX_total_dt / mid_points(X_total)

    F = V_interp * D
    F_direct = US(
        proc_df["t"].to_numpy(), proc_df.eval("CF + BF").to_numpy()
    ).derivative()(ts)

    ax.plot(ts, F_direct, "k-")
    ax.plot(ts, F, "r--")

fig.tight_layout()


# %% ###################################################################################
proc = "DoE1_R1"
data.online.query(f"process == '{proc}'").eval("CF + BF").plot()

# %% ###################################################################################


fig, axes = plt.subplots(6, 2, figsize=(12, 15))

for ax, proc in zip(axes.ravel(), data.processes):
    ax.set_title(proc)

    ctrl = data.linear_controls.get_by_exp_name(proc)

    ts = jnp.linspace(ctrl.ts[0], ctrl.ts[-1], 101)

    X = data.splines[proc]["X"](ts)
    D = jax.vmap(ctrl.evaluate)(ts)[:, 0]

    dX_dt = data.splines[proc]["X"].derivative()(ts)
    mu_1 = dX_dt / X + D

    V_interp = jnp.interp(
        ts,
        data.online.query(f"process == '{proc}'")["t"].to_numpy(),
        data.online.query(f"process == '{proc}'")["V"].to_numpy(),
    )

    X_total = US(ts, X * V_interp)
    mu_2 = X_total.derivative()(ts) / X_total(ts)

    F = V_interp * D
    V_virt_1 = V_interp[0] + acc_integrate(F, ts, initial=0)
    X_total_2 = US(ts, V_virt_1 * X)
    mu_3 = X_total_2.derivative()(ts) / X_total_2(ts)

    ax.plot(ts, mu_1, "k-")
    ax.plot(ts, mu_2, "b+:")
    ax.plot(ts, mu_3, "r.-")

    new_min = -(np.abs(ax.get_ylim()[0]) * 0.1)
    new_max = ax.get_ylim()[1]
    ax.set_ylim(new_min, new_max)
    ax.axhline(0.0, color="grey", linestyle=":")

fig.tight_layout()

# plt.plot(ts, X_total)

# %% ###################################################################################


fig, axes = plt.subplots(6, 2, figsize=(10, 15))

for ax, proc in zip(axes.ravel(), data.processes):
    ax.set_title(proc)

    df = data.online.query(f"process == '{proc}'")
    ts = df["t"].to_numpy()
    V = df["V"].to_numpy()
    CF = df["CF"].to_numpy()
    BF = df["BF"].to_numpy()

    F = US(ts, CF + BF).derivative()(ts)

    dV_dt = jnp.diff(V) / jnp.diff(ts)
    mask = dV_dt >= 0
    dV_dt_pos = dV_dt[mask]
    ts_pos = mid_points(ts)[mask]
    F2 = US(ts_pos, dV_dt_pos)(ts)

    V_virt_1 = V[0] + acc_integrate(dV_dt_pos, ts_pos, initial=0)
    F3 = US(ts_pos, V_virt_1).derivative()(ts)

    ax.plot(ts, F, "k-")
    # ax.plot(ts, F2, "r-")
    ax.plot(ts, F3, "b-")
    ax.axhline(0.0, color="grey", linestyle=":")

fig.tight_layout()

# %% ###################################################################################

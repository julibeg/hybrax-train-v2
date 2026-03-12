# %% ###################################################################################
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import h5py
import importlib
import numpy as np
from scipy.interpolate import BSpline

import store

# %% ###################################################################################
importlib.reload(store)

jax.config.update("jax_enable_x64", True)

h5_file = "processed-v1.h5"
store = store.SharedBreakPowerBasisStore.from_hdf5(h5_file)

print("SharedBreakPowerBasisStore built")
print("  n_experiments:", store.n_experiments)
print("  n_traces_total:", store.n_traces_total)
print("  exp_names:", store.exp_names)
print("  trace_names:", store.trace_names)
print("  break_stride:", store.break_stride)
print("  n_traces:", store.n_traces)
print("  piece_stride:", store.piece_stride)
print("  exp_t_start:", jnp.array(store.exp_t_start))
print("  exp_t_end:", jnp.array(store.exp_t_end))
print("  exp_range_start:", jnp.array(store.exp_range_start))
print("  exp_range_end:", jnp.array(store.exp_range_end))

exp_i = 0
t = 1.0
vals = store.evaluate_all_traces(exp_i, t)
print(f"Example evaluate_all_traces(exp={exp_i}, t={t}):")
print(vals)
# %% ###################################################################################
dir(store)
store.coeffs.shape
len(store.coeffs) / 12
# %% ###################################################################################
store
store.evaluate_all_traces(exp_i, t)
# %% ###################################################################################
jnp.isinf(store.breaks).sum(axis=1)
# %% ###################################################################################
h5 = h5py.File(h5_file, "r")

for exp_id, exp in h5["experiments"].items():
    print(exp_id)
    s_tot = 0
    for trace_id, trace in exp["interpolation"].items():
        s = sum(len(seg["knots"][:]) for seg in trace.values())
        s_tot += s
        print(f"    {trace_id}: {s:>3d}", end="")
    print(f"\t\ttotal: {s_tot:>3d}")
# %% ###################################################################################
exp_id = list(h5["experiments"].keys())[0]
trace_name = "V"
trace_idx = store.trace_names.index(trace_name)

t = h5["experiments"][exp_id]["raw"][trace_name]["time"]
vals = h5["experiments"][exp_id]["raw"][trace_name]["value"]

t_eval = jnp.linspace(store.exp_t_start[exp_i], store.exp_t_end[exp_i], 10001)
vals_eval = jax.vmap(lambda t: store.evaluate_all_traces(exp_i, t))(t_eval)[
    :, trace_idx
]
# %% ###################################################################################
fig = go.Figure()
fig.add_trace(go.Scatter(x=t, y=vals, mode="markers+lines", name="raw"))
fig.add_trace(go.Scatter(x=t_eval, y=vals_eval, mode="lines"))

# Rebuild and plot per-segment B-splines directly from HDF5 interpolation params
segments_group = h5["experiments"][exp_id]["interpolation"][trace_name]
segment_ids = sorted(
    segments_group.keys(),
    key=lambda s: int(s.split("_")[-1]) if s.split("_")[-1].isdigit() else s,
)

for segment_id in segment_ids:
    segment = segments_group[segment_id]
    knots = np.asarray(segment["knots"], dtype=float)
    coeffs = np.asarray(segment["coeffs"], dtype=float)
    k = int(segment.attrs.get("degree", len(knots) - len(coeffs) - 1))

    spline = BSpline(knots, coeffs, k, extrapolate=True)
    t_start = float(knots[k])
    t_end = float(knots[-k - 1])
    t_seg = np.linspace(t_start, t_end, 600)
    y_seg = spline(t_seg)

    fig.add_trace(
        go.Scatter(
            x=t_seg,
            y=y_seg,
            mode="lines",
            line_dash="dash",
            name=f"{segment_id} (BSpline)",
        )
    )
fig

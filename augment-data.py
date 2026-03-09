import argparse
import numpy as np
import os
import multiprocessing as mp

import matplotlib.pyplot as plt

import h5py
from etils import epath

# force jax to use cpu (must be set before importing jax)
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

import parse_data  # noqa: E402


N_TRACES_PER_EXP = 200
N_TIME_POINTS_PER_TRACE = 100
P_TRUNCATED_SAMPLE = 0.5
TRUNCATE_END_ONLY = False
MIN_WINDOW_FRACTION = 0.3
CLIP_AT_ZERO = True
MAX_CPUS = os.cpu_count() // 2
# H5 variable names for state splines; order must match VAR_NAMES
STATE_H5_VAR_NAMES = ("G", "X", "P")
# output column names for the offline DataFrame and augmented data
VAR_NAMES = ["S", "X", "P"]
# scale factors for noise std per variable [S, X, P] (scale up S because most
# measurements are near zero and have very low absolute std)
ERR_STD_SCALE_FACTORS = np.array([1.5, 1.0, 1.0], dtype=float)
# "additive" or "multiplicative" (log-normal)
NOISE_MODEL = ["add", "mult"][1]

# globals initialized in worker processes
G_STATE_STORE = None
G_ERR_STDS = None
G_T_END_BY_PROC = None
G_PROC_NAMES = None


def get_err_stds(state_store, proc_names, offline_df):
    # get std between the splines and the measured data
    squared_diffs = [list() for _ in range(len(VAR_NAMES))]
    for proc_idx, proc_name in enumerate(proc_names):
        df = offline_df.query(f"process == '{proc_name}'")
        for j, var in enumerate(VAR_NAMES):
            ts = jnp.array(df["t"].values)
            pred = np.array(state_store.eval_many(proc_idx, j, ts))
            measured = df[var].values.copy()
            # for glycine we often have a lot of zeros, so we need to mask them out
            measured[measured == 0] = np.nan
            squared_diffs[j].append((pred - measured) ** 2)

    squared_diffs = np.stack(tuple(map(np.concatenate, squared_diffs))).T

    err_stds = []
    for col in squared_diffs.T:
        vals = col[~np.isnan(col)]
        n = len(vals)
        err_stds.append(np.sqrt(vals.sum() / (n - 1)))
    return np.array(err_stds)


def sample_uniform_window_over_min_length(key, total_time, min_length):
    """
    Sample a time window uniformly subject to a minimum duration.

    The sampling is: `t_start` ~ Uniform(0, `total_time` - `min_length`), then `length`
    ~ Uniform(`min_length`, `total_time` - `t_start`), and `t_end` = `t_start` +
    `length`.

    Args:
        key: PRNGKey for randomness
        total_time: total available duration (e.g., `exp.t_end`)
        min_length: minimal window length to respect

    Returns:
        (`t_start`, `t_end`, `length`) as scalar arrays
    """

    # guard against pathological inputs
    max_start = jnp.maximum(0.0, total_time - min_length)
    start_key, len_key = jax.random.split(key)
    t_start = jax.random.uniform(start_key, (), minval=0.0, maxval=max_start)
    max_len = jnp.maximum(min_length, total_time - t_start)
    length = jax.random.uniform(len_key, (), minval=min_length, maxval=max_len)
    t_end = t_start + length
    return t_start, t_end, length


def _init_worker(state_store, err_stds, t_end_by_exp, proc_names):
    """
    Initialize worker process state.
    """
    global G_STATE_STORE, G_ERR_STDS, G_T_END_BY_PROC, G_PROC_NAMES
    G_STATE_STORE = state_store
    G_ERR_STDS = err_stds
    G_T_END_BY_PROC = t_end_by_exp
    G_PROC_NAMES = proc_names


def simulate_experiment_traces(exp_name, key):
    """
    Simulate `N_TRACES_PER_EXP` traces for a single experiment.

    Args:
        exp_name: name of the experiment to simulate.
        key: JAX PRNGKey.

    Returns:
        (exp_name, per_exp_sim) where per_exp_sim has shape
        (N_TRACES_PER_EXP, N_TIME_POINTS_PER_TRACE, 1 + len(VAR_NAMES)). First column
        is time, followed by variables in VAR_NAMES order.
    """

    # use globals set by _init_worker
    t_end_total = float(G_T_END_BY_PROC[exp_name])
    exp_idx = G_PROC_NAMES.index(exp_name)

    per_exp_sim = []
    for _ in range(N_TRACES_PER_EXP):
        simulated_traces = []
        choice_key, window_key, ts_key, noise_key, key = jax.random.split(key, 5)

        t_start = 0
        t_end = t_end_total

        # maybe sample a truncated window while keeping the number of points fixed
        if P_TRUNCATED_SAMPLE == 0.0:
            do_trunc = False
        else:
            do_trunc = bool(jax.random.bernoulli(choice_key, p=P_TRUNCATED_SAMPLE))
        if do_trunc:
            min_len = MIN_WINDOW_FRACTION * t_end
            if TRUNCATE_END_ONLY:
                # all truncated samples start at 0 and end at a random time
                t_start = 0
                t_end = jax.random.uniform(window_key, (), minval=min_len, maxval=t_end)
            else:
                # truncated samples start at a random time and end at a random time
                # (with at least `min_len` between them)
                t_start, t_end, _ = sample_uniform_window_over_min_length(
                    window_key, t_end, min_len
                )

        ts = jax.random.uniform(
            ts_key, N_TIME_POINTS_PER_TRACE, minval=t_start, maxval=t_end
        ).sort()

        simulated_traces.append(ts)
        var_noise_keys = jax.random.split(noise_key, len(VAR_NAMES))
        for j, var in enumerate(VAR_NAMES):
            base_values = G_STATE_STORE.eval_many(exp_idx, j, jnp.array(ts))

            if NOISE_MODEL == "add":
                # add gaussian noise with absolute std from residuals
                noise_level = (
                    jax.random.normal(var_noise_keys[j], N_TIME_POINTS_PER_TRACE)
                    * G_ERR_STDS[j]
                )
                values = base_values + noise_level
            elif NOISE_MODEL == "mult":
                # derive relative std from absolute std by normalizing with a robust
                # scale use mean of positive base values to avoid division by ~0
                positive_mask = base_values > 0
                positive_mean = jnp.where(
                    jnp.any(positive_mask),
                    jnp.mean(base_values[positive_mask]),
                    jnp.mean(base_values),
                )
                ref_scale = jnp.maximum(positive_mean, 1e-8)

                rel_std = G_ERR_STDS[j] / ref_scale
                # convert CoV to log-normal sigma: sigma = sqrt(log(1 + rel_std^2))
                sigma = jnp.sqrt(jnp.log1p(rel_std * rel_std))
                # choose mean of log to keep E[factor] = 1
                log_mean = -0.5 * sigma * sigma
                # sample equivalent to lognormal by exponentiating a normal draw
                z = jax.random.normal(var_noise_keys[j], (N_TIME_POINTS_PER_TRACE,))
                factors = jnp.exp(log_mean + sigma * z)
                values = base_values * factors
            else:
                raise ValueError(f"unknown NOISE_MODEL '{NOISE_MODEL}'")

            # clip at 0 if requested
            if CLIP_AT_ZERO:
                values = jnp.clip(values, 0, None)
            simulated_traces.append(values)
        per_exp_sim.append(jnp.stack(simulated_traces).T)

    per_exp_sim = jnp.stack(per_exp_sim)
    return exp_name, np.asarray(per_exp_sim)


def plot_splines_with_err_std_and_augmented(
    offline_df, state_store, proc_names, err_stds, var_names, hdf5_path
):
    """
    Plot splines, offline data, standard deviation bands, and overlay all simulated
    samples as faint background scatter for each process.
    """

    n_processes = len(proc_names)
    n_vars = len(var_names)

    fig, axes = plt.subplots(
        n_processes,
        n_vars,
        figsize=(4 * n_vars, 3 * n_processes),
    )
    if n_processes == 1:
        axes = axes.reshape(1, -1)
    if n_vars == 1:
        axes = axes.reshape(-1, 1)

    spline_color = "#2E86AB"
    data_color = "#F24236"
    error_band_color = "#A23B72"
    simulated_color = "#888888"

    with h5py.File(hdf5_path, "r") as h5f:
        for i, process_name in enumerate(proc_names):
            df = offline_df.query(f"process == '{process_name}'")
            sim = h5f[process_name][:]  # shape: (n_traces, n_points, 1 + n_vars)

            for j, var in enumerate(var_names):
                ax = axes[i, j]

                # background simulated samples
                ts_all = sim[:, :, 0].ravel()
                vals_all = sim[:, :, j + 1].ravel()
                ax.scatter(
                    ts_all,
                    vals_all,
                    s=3,
                    color=simulated_color,
                    alpha=0.5,
                    linewidths=0,
                    zorder=1,
                )

                # spline curve evaluated via store
                t_min, t_max = df["t"].min(), df["t"].max()
                t_smooth = jnp.linspace(t_min, t_max, 200)
                spline_values = np.array(state_store.eval_many(i, j, t_smooth))
                ax.plot(
                    np.array(t_smooth),
                    spline_values,
                    color=spline_color,
                    linewidth=2,
                    label="Spline fit",
                    zorder=3,
                )

                # offline measured points
                valid_mask = ~np.isnan(df[var].values)
                ax.scatter(
                    df["t"].values[valid_mask],
                    df[var].values[valid_mask],
                    color=data_color,
                    alpha=0.7,
                    s=20,
                    label="Offline data",
                    zorder=4,
                )

                # error bands (unscaled, showing actual fit residuals)
                std_val = err_stds[j]
                ax.fill_between(
                    np.array(t_smooth),
                    spline_values - std_val,
                    spline_values + std_val,
                    color=error_band_color,
                    alpha=0.2,
                    label=f"±{std_val:.3f} std",
                    zorder=2,
                )

                if i == 0:
                    ax.set_title(f"{var}", fontsize=12, fontweight="bold")
                if j == 0:
                    ax.set_ylabel(f"{process_name}\nConcentration", fontsize=10)
                if i == n_processes - 1:
                    ax.set_xlabel("Time [h]", fontsize=10)

                ax.grid(True, alpha=0.3)
                ax.set_xlim(t_min, t_max)

    fig.suptitle(
        "Spline Fits, Offline Data, and Simulated Samples",
        fontsize=14,
        fontweight="bold",
        y=1.0,
    )

    plt.tight_layout()

    return fig, axes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="augment/simulate traces from processed spline data"
    )
    parser.add_argument(
        "input_file",
        type=epath.Path,
        help="path to processed-v1.h5",
    )
    parser.add_argument(
        "-o",
        "--outdir",
        type=epath.Path,
        default=epath.Path("augmented-data"),
        help="output directory root (default: 'augmented-data')",
    )
    args = parser.parse_args()

    state_store = parse_data.load_state_splines_from_hdf5(
        args.input_file, STATE_H5_VAR_NAMES
    )
    exp_names = list(state_store.experiment_names)

    offline_df = parse_data.extract_raw_df(
        args.input_file, exp_names, STATE_H5_VAR_NAMES, tuple(VAR_NAMES)
    )

    with h5py.File(str(args.input_file), "r") as h5:
        t_end_by_exp = {
            exp_name: float(h5["experiments"][exp_name].attrs["range_end"])
            for exp_name in exp_names
        }

    orig_err_stds = get_err_stds(state_store, exp_names, offline_df)
    scaled_err_stds = orig_err_stds * ERR_STD_SCALE_FACTORS

    # create directory if it doesn't exist
    out_dir = args.outdir / (
        "_".join(
            [
                f"{N_TRACES_PER_EXP}-traces",
                f"{N_TIME_POINTS_PER_TRACE}-points",
                f"{P_TRUNCATED_SAMPLE}-trunc",
                "end-only" if TRUNCATE_END_ONLY else "full",
                f"{MIN_WINDOW_FRACTION}-minlen",
                f"{NOISE_MODEL}-noise",
                "clip" if CLIP_AT_ZERO else "noclip",
            ]
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    hdf5_path = out_dir / "data.h5"
    plot_path = out_dir / "plot.png"

    # parallel simulate per experiment using spawn start method (jax-safe)
    keys = jax.random.split(jax.random.PRNGKey(0), len(exp_names))

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=min(MAX_CPUS, len(exp_names)),
        initializer=_init_worker,
        initargs=(state_store, scaled_err_stds, t_end_by_exp, exp_names),
    ) as pool:
        results = pool.starmap(simulate_experiment_traces, zip(exp_names, keys))

    # turn the `results` list into a dict so that we can maintain the order of
    # `exp_names` that we read from the H5 file
    results = dict(results)

    # write simulated traces for plotting/inspection
    with h5py.File(hdf5_path, "w") as h5f:
        h5f.attrs["var_names"] = VAR_NAMES
        # also store exp names so that we can read them in original order
        h5f.attrs["proc_names"] = exp_names
        for exp_name in exp_names:
            h5f.create_dataset(
                exp_name,
                data=results[exp_name],
                compression="gzip",
                compression_opts=6,
            )
            print(f"Added {exp_name} to h5 file")

    fig_sim, axes_sim = plot_splines_with_err_std_and_augmented(
        offline_df, state_store, exp_names, orig_err_stds, VAR_NAMES, hdf5_path
    )
    fig_sim.savefig(str(plot_path), dpi=200, bbox_inches="tight")
    print(f"Saved plot to '{plot_path}'")
    plt.close(fig_sim)

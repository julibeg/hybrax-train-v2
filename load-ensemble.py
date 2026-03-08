# %% ###################################################################################
from __future__ import annotations

import re

from etils import epath
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import jax
import jax.numpy as jnp
from jaxtyping import Array
import equinox as eqx
import optax
import orbax.checkpoint as ocp

import parse_data
import custom
from wrapper import HybridWrapper
from config import Config, load_config, FoldConfig
from util import metrics

Path = epath.Path
# %% ###################################################################################
Y_XS = 0.627
Y_PS = 0.652


def load_offline_and_control_splines(parsed_data_path: str | Path = "parsed/data.h5"):
    """
    Load parsed data from HDF5; return offline dataframe indexed by `process`,
    experiment names, and control splines for all experiments.
    """
    parsed_data = parse_data.ParsedData.from_hdf5(parsed_data_path)
    offline_df = parsed_data.offline.set_index("process")
    all_control_splines = parsed_data.linear_controls
    experiment_names = all_control_splines.experiment_names
    return offline_df, experiment_names, all_control_splines


def get_template(
    config: Config,
    parsed_data: parse_data.ParsedData,
    key: Array | None = None,
) -> dict:
    """
    Create a template HybridWrapper for loading checkpoints.

    Args:
        config: Config object with model and training parameters
        parsed_data: ParsedData object with controls and data
        key: Random key for model initialization (optional)
    """
    if key is None:
        key = jax.random.PRNGKey(0)
    key, model_key = jax.random.split(key)

    # create a temporary config with a dummy fold if fold is None
    # this is needed for PreProcessor which expects config.fold.validation_index
    # when fold is None, we'll use index 0 (which will be excluded, but that's ok
    # since we're just creating a template for loading)
    temp_config = config
    if config.fold is None:
        temp_config = config.model_copy(
            update={"fold": FoldConfig(validation_index=0, ckpt_dir=Path("dummy"))}
        )

    model = custom.Model(config=temp_config, parsed_data=parsed_data, key=model_key)
    preprocessor = custom.PreProcessor(config=temp_config, parsed_data=parsed_data)
    postprocessor = custom.PostProcessor(config=temp_config, parsed_data=parsed_data)
    rhs = custom.RHS()
    per_process_args = custom.PerProcessArgs(
        config=temp_config, parsed_data=parsed_data
    )

    model_template = HybridWrapper(
        model=model,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        ode_rhs=rhs,
        all_ctrl_interps=parsed_data.linear_controls,
        per_process_args=per_process_args,
        train_initial_states=temp_config.training.train_initial_states,
    )

    optimizer = optax.chain(
        optax.adamw(learning_rate=1e-3, weight_decay=1e-1),
        optax.clip_by_global_norm(1e3),
    )
    opt_state_template = optimizer.init(eqx.filter(model_template, eqx.is_array))
    cpkt_template = {
        "model": model_template,
        "opt_state": opt_state_template,
        "epoch": 0,
    }
    return cpkt_template


def load_model(
    ckpt_path: Path,
    config: Config,
    parsed_data: parse_data.ParsedData,
):
    """
    Load a model from a checkpoint.

    Args:
        ckpt_path: Path to checkpoint directory
        config: Config object
        parsed_data: ParsedData object
    """
    cpkt_template = get_template(config, parsed_data)
    loaded_ckpt = ocp.StandardCheckpointer().restore(
        ckpt_path,
        cpkt_template,
    )
    return loaded_ckpt["model"]


@eqx.filter_jit
def predict(model: HybridWrapper, ts: Array, y0: Array, exp_index: int):
    solution = model(
        ts=ts,
        y0=y0,
        exp_index=jnp.asarray(exp_index),
        save_all=True,
    )
    # extract state variables from solution
    # when save_all=True, solution.ys is a tuple: (state_vars, controls, ode_params)
    # state_vars has shape (n_points, 3)
    return solution.ys[0]


def predict_ensemble(
    ensemble: list[HybridWrapper],
    exp_index: int,
    ts_eval: Array,
    y0: Array,
    print_progress: bool = True,
):
    """
    Predict using an ensemble of models.

    Args:
        ensemble: List of HybridWrapper models
        exp_index: Experiment index to use for controls
        ts_eval: Time points to evaluate at
        y0: Initial state [S0, X0, P0]
        print_progress: Whether to print progress
        **kwargs: Additional kwargs to pass to model.__call__
    """
    preds = []
    for i, model in enumerate(ensemble):
        preds.append(predict(model, ts_eval, y0, exp_index))
        if print_progress:
            print(f"{i + 1}/{len(ensemble)} done")
    # turn into arrays: stack predictions from all models
    # each pred is (n_points, 3), after stacking we get (n_models, n_points, 3)
    pred_arrs = jnp.stack(preds, axis=0)
    # return as separate arrays: (n_models, n_points) for each variable
    return pred_arrs[:, :, 0], pred_arrs[:, :, 1], pred_arrs[:, :, 2]


folds_dir = Path("checkpoints/lstm-16-16-16-run-001").resolve()

selected_epochs_str = (
    pd.read_csv(folds_dir / "best_possible_overall_r2_per_variable.csv")
    .query('best_for == "mean(X,P)"')
    .squeeze()["selected_epochs"]
)

selected_epochs = []
for fold in selected_epochs_str.split(";"):
    fold_idx, epoch = map(int, re.search(r"(\d+).*epoch_(\d+)", fold).groups())
    selected_epochs.append(
        {
            "fold_idx": fold_idx,
            "epoch": epoch,
            "path": fold,
        }
    )

selected_epochs = pd.DataFrame(selected_epochs).set_index("fold_idx")
# %% ###################################################################################
# some hand-selected epochs instead of the first one (which had the lowest val loss for
# these folds but still very bad training loss)
f02 = 200
f08 = 50
selected_epochs.loc[2] = [f02, f"fold-002/epoch_{f02:05d}"]
selected_epochs.loc[8] = [f08, f"fold-008/epoch_{f08:05d}"]
selected_epochs.sort_values("epoch")
# %% ###################################################################################
# use the last epoch for each fold
# for i in selected_epochs.index:
#     selected_epochs.loc[i] = [200, f"fold-{i:03d}/epoch_00200"]
# %% ###################################################################################
# load config from base checkpoint directory (where run-loo.py saves it)
config_path = folds_dir / "config.json"
if not config_path.exists():
    raise FileNotFoundError(f"Could not find config.json in {folds_dir}")

config = load_config(config_path)
parsed_data = parse_data.ParsedData.from_hdf5(config.paths.parsed_data_path)

offline_df, experiment_names, all_control_splines = load_offline_and_control_splines(
    config.paths.parsed_data_path
)

ensemble = []

for _, row in selected_epochs.iterrows():
    ckpt_path = folds_dir / row["path"] / "state"
    model = load_model(ckpt_path, config, parsed_data)
    ensemble.append(model)
# %% ###################################################################################
all_smooth_preds = {}
mean_preds = {}

# first predict; then plot
for exp_idx, exp_name in enumerate(experiment_names):
    exp_off = offline_df.loc[exp_name].sort_values("t")
    t_min = float(exp_off["t"].min())
    t_max = float(exp_off["t"].max())
    ts_smooth = jnp.linspace(t_min, t_max, 30)

    S0 = float(exp_off.iloc[0]["S"])
    X0 = float(exp_off.iloc[0]["X"])
    P0 = float(exp_off.iloc[0]["P"])
    y0 = jnp.array([S0, X0, P0])

    # smooth predictions for plotting
    S_smooth, X_smooth, P_smooth = predict_ensemble(
        ensemble,
        exp_index=exp_idx,
        ts_eval=ts_smooth,
        y0=y0,
        print_progress=False,
    )
    all_smooth_preds[exp_name] = (ts_smooth, S_smooth, X_smooth, P_smooth)

    # predict at original time points
    S_pred, X_pred, P_pred = predict_ensemble(
        ensemble,
        exp_index=exp_idx,
        ts_eval=exp_off["t"].to_numpy(),
        y0=y0,
        print_progress=False,
    )

    mean_preds[exp_name] = (
        exp_off["t"],
        S_pred.mean(axis=0),
        X_pred.mean(axis=0),
        P_pred.mean(axis=0),
    )
    print(f"{exp_name} done")
# %% ###################################################################################
mean_preds_df = []

for exp_name, mp in mean_preds.items():
    df = pd.DataFrame(np.asarray(mp)).T
    df.columns = ["t", "S", "X", "P"]
    df["process"] = exp_name
    df.set_index("process", inplace=True)
    mean_preds_df.append(df)

mean_preds_df = pd.concat(mean_preds_df)
# %% ###################################################################################
nmae_x = metrics.NMAE(mean_preds_df["X"].values, offline_df["X"].values)
nmae_p = metrics.NMAE(mean_preds_df["P"].values, offline_df["P"].values)
nmae_s = metrics.NMAE(mean_preds_df["S"].values, offline_df["S"].values)

print(f"NMAE X: {nmae_x:3f}")
print(f"NMAE P: {nmae_p:3f}")
print(f"NMAE S: {nmae_s:3f}")
print("---------------")
print(f"NMAE XP: {np.mean([nmae_x, nmae_p]):3f}")
print(f"NMAE SXP: {np.mean([nmae_s, nmae_x, nmae_p]):3f}")
# %% ###################################################################################
r2_x = metrics.R2(mean_preds_df["X"].values, offline_df["X"].values)
r2_p = metrics.R2(mean_preds_df["P"].values, offline_df["P"].values)
r2_s = metrics.R2(mean_preds_df["S"].values, offline_df["S"].values)

print(f"R2 X: {r2_x:3f}")
print(f"R2 P: {r2_p:3f}")
print(f"R2 S: {r2_s:3f}")
print("---------------")
print(f"R2 XP: {np.mean([r2_x, r2_p]):3f}")
print(f"R2 SXP: {np.mean([r2_s, r2_x, r2_p]):3f}")
# %% ###################################################################################
fig, axes = plt.subplots(
    12,
    3,
    figsize=(12, 36),
    sharex=True,
    sharey="col",
)

T_axes = []
T_lims = [np.inf, -np.inf]

for ax_row, exp_name in zip(axes, experiment_names):
    ax_row[0].set_ylabel(exp_name)
    ts_smooth, *smooth_pred_arrs = all_smooth_preds[exp_name]
    ts_pred, *mean_pred_arrs = mean_preds[exp_name]
    # evaluate temperature from control splines for overlay
    exp_idx = all_control_splines.get_exp_index(exp_name)
    ctrl_interp = all_control_splines.get_interp(jnp.asarray(exp_idx))
    T_smooth = jax.vmap(ctrl_interp.evaluate)(ts_smooth)[
        :, 2
    ]  # T is the 3rd control variable
    for ax, smooth_pred_arr, mean_pred_arr, color, var_name in zip(
        ax_row,
        smooth_pred_arrs,
        mean_pred_arrs,
        ["black", "red", "blue"],
        ["S", "X", "P"],
    ):
        if (ax_row == axes[0]).all():
            ax.set_title(var_name)
        exp_off = offline_df.loc[exp_name].sort_values("t")

        # plot shaded area of std of smoothed predictions
        mean_smooth = jnp.mean(smooth_pred_arr, axis=0)
        std_smooth = jnp.std(smooth_pred_arr, axis=0)
        ax.fill_between(
            ts_smooth,
            mean_smooth - std_smooth,
            mean_smooth + std_smooth,
            alpha=0.3,
            color=color,
        )

        ax.plot(ts_pred, mean_pred_arr, "--", linewidth=2, color=color)
        for smooth_arr in smooth_pred_arr:
            ax.plot(ts_smooth, smooth_arr, ":", alpha=0.5, color=color)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

        ax.plot(exp_off["t"], exp_off[var_name], "-o", color=color)

        # overlay temperature on a secondary y-axis
        ax2 = ax.twinx()
        ax2.plot(ts_smooth, T_smooth, color="tab:orange", linewidth=0.75)
        ax2.set_ylabel("T", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")
        T_lims[0] = min(T_lims[0], ax2.get_ylim()[0])
        T_lims[1] = max(T_lims[1], ax2.get_ylim()[1])
        T_axes.append(ax2)

for ax in T_axes:
    ax.set_ylim(T_lims)

fig.tight_layout()


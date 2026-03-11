from __future__ import annotations

import time
from typing import TYPE_CHECKING

from etils import epath
import pandas as pd

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int
import equinox as eqx
import optax
import orbax.checkpoint as ocp

import data_loader
from config import Config
from wrapper import HybridWrapper


if TYPE_CHECKING:
    from torch.utils.data import DataLoader


def mse(
    pred: Float[Array, " n_points"], true: Float[Array, " n_points"]
) -> Float[Array, ""]:
    """Mean squared error between two arrays."""
    return ((pred - true) ** 2).mean()


LOSS_FN = mse


class Trainer:
    # store the partitioned model (we're returning the combined model in the
    # `ODE_wrapper` property)
    ODE_model_params: HybridWrapper
    ODE_model_static: HybridWrapper
    experiment_names: tuple[str]
    measured_data: tuple[Float[Array, " n_points 4"], ...]
    train_dataloader: DataLoader[
        tuple[Float[Array, "batch_samples n_points 4"], Int[Array, " batch_samples"]]
    ]
    val_dataloader: DataLoader[
        tuple[Float[Array, "batch_samples n_points 4"], Int[Array, " batch_samples"]]
    ]
    optimizer: optax.GradientTransformation
    opt_state: optax.OptState
    orig_ckpt_path: epath.Path | None
    save_ckpt_dir: epath.Path
    checkpointer: ocp.Checkpointer
    total_epoch: int
    config: Config

    def __init__(
        self,
        *,
        ODE_model: HybridWrapper,
        measured_data: Float[Array, " n_exps n_points 4"],
        optimizer: optax.GradientTransformation,
        config: Config,
    ):
        # make sure the checkpoint directory exists
        # partition the model
        self.ODE_model_params, self.ODE_model_static = ODE_model.partition()
        self.experiment_names = self.ODE_model_static.all_ctrl_interps.experiment_names
        self.measured_data = measured_data
        self.optimizer = optimizer
        self.opt_state = optimizer.init(self.ODE_model_params)
        self.checkpointer = ocp.StandardCheckpointer()
        self.config = config
        self.total_epoch = 0

        # get the train and validation dataloaders from the augmented dataset
        self.train_dataloader, self.val_dataloader = (
            data_loader.create_dataloaders_from_HDF5_file(
                self.config.paths.augmented_data_path,
                validation_exp_indices=self.config.fold.validation_index,
                data_dtype=self.config.training.data_dtype,
                process_index_dtype=self.config.training.process_index_dtype,
                train_dataloader_kwargs={
                    "batch_size": self.config.training.batch_size,
                    "shuffle": True,
                    # drop last batch if it's not a multiple of the batch size (to avoid
                    # loss function recompilation)
                    "drop_last": True,
                },
                val_dataloader_kwargs={
                    "batch_size": self.config.training.batch_size,
                },
            )
        )

        if self.config.paths.load_ckpt_path is not None:
            self.load_ckpt(self.config.paths.load_ckpt_path)
        else:
            self.orig_ckpt_path = None

    @property
    def ODE_model(self) -> HybridWrapper:
        return eqx.combine(self.ODE_model_params, self.ODE_model_static)

    def load_ckpt(self, load_ckpt_path: epath.Path):
        # TODO: does this still work? Add tests!
        load_ckpt_path = find_checkpoint(load_ckpt_path)
        # for loading an orbax checkpoint, we need a template first
        cpkt_template = {
            "model": self.ODE_model,
            "opt_state": self.opt_state,
            "epoch": 0,
        }
        loaded_ckpt = self.checkpointer.restore(load_ckpt_path, cpkt_template)
        self.ODE_model_params, self.ODE_model_static = loaded_ckpt["model"].partition()
        self.opt_state = loaded_ckpt["opt_state"]
        self.total_epoch = loaded_ckpt["epoch"]
        self.orig_ckpt_path = load_ckpt_path

    def train(self):
        epochs = self.config.training.epochs
        save_every = self.config.training.save_every
        first_epoch = True
        for _ in range(epochs):
            # we count epochs this way because that's easier when resuming (and counting
            # the total number of epochs)
            self.total_epoch += 1
            start_time = time.time()

            epoch_train_loss = 0.0
            epoch_train_samples = 0

            # update the model for each batch in the training data loader
            for batch_idx, (batch_arr, batch_exp_indices) in enumerate(
                self.train_dataloader
            ):
                # time batch 0 of epoch 1 separately: it includes JIT compilation
                compile_batch = first_epoch and batch_idx == 0
                if compile_batch:
                    batch_t0 = time.time()

                result = make_step(
                    model_params=self.ODE_model_params,
                    model_static=self.ODE_model_static,
                    optimizer=self.optimizer,
                    opt_state=self.opt_state,
                    batch_arr=batch_arr,
                    batch_exp_indices=batch_exp_indices,
                    max_steps=self.config.training.dfx_max_steps,
                )

                if compile_batch:
                    jax.block_until_ready(result)
                    batch_elapsed = time.time() - batch_t0
                    print(
                        f"[epoch 1, batch 0] compile+step: {batch_elapsed:.2f}s",
                        flush=True,
                    )

                (
                    self.ODE_model_params,
                    self.opt_state,
                    batch_mean_loss,
                    _batch_loss_arr,
                    grad_norm,
                ) = result
                epoch_train_loss += batch_mean_loss * len(batch_exp_indices)
                epoch_train_samples += len(batch_exp_indices)

            epoch_train_loss /= epoch_train_samples

            elapsed_time = time.time() - start_time

            # only save checkpoint if `save_every` is set to a positive number
            if save_every > 0 and (first_epoch or self.total_epoch % save_every == 0):
                # get the validation loss
                val_loss = get_validation_loss(
                    model_params=self.ODE_model_params,
                    model_static=self.ODE_model_static,
                    val_dataloader=self.val_dataloader,
                    max_steps=self.config.training.dfx_max_steps,
                )
                # directory for this epoch
                save_dir = self.config.fold.ckpt_dir / f"epoch_{self.total_epoch:05d}"

                # checkpoint the model alongside optimizer state and metadata
                state = {
                    "model": self.ODE_model,
                    "opt_state": self.opt_state,
                    "epoch": self.total_epoch,
                }

                self.checkpointer.save(save_dir / "state", state)

                # save summary artifacts and print the progress to the console
                self.save_summary_and_print(
                    save_dir,
                    aug_train_loss=float(epoch_train_loss),
                    aug_val_loss=float(val_loss),
                    grad_norm=float(grad_norm),
                    elapsed_time=elapsed_time,
                )

            first_epoch = False

    def create_summary_df(
        self,
        ts: Float[Array, " n_points"],
        state_vars: Float[Array, " n_points ..."],
        controls: Float[Array, " n_points ..."],
        ode_params: Float[Array, " n_points ..."],
    ) -> pd.DataFrame:
        """Creates a `pd.DataFrame` for saving to disk."""

        state_vars = ensure_2d_with_columns(state_vars)
        controls = ensure_2d_with_columns(controls)
        ode_params = ensure_2d_with_columns(ode_params)

        if not len(state_vars) == len(controls) == len(ode_params):
            raise ValueError(
                "State vars, controls, and ode params must have the same length."
            )

        if state_vars.shape[1] != len(self.config.metadata.state_var_names):
            raise ValueError("Unexpected number of state var columns.")
        if controls.shape[1] != len(self.config.metadata.control_names):
            raise ValueError("Unexpected number of control columns.")
        if ode_params.shape[1] != len(self.config.metadata.ode_param_names):
            raise ValueError("Unexpected number of ODE param columns.")

        df = pd.DataFrame(
            data=jnp.column_stack([state_vars, controls, ode_params]),
        )
        df.columns = [
            *self.config.metadata.state_var_names,
            *self.config.metadata.control_names,
            *self.config.metadata.ode_param_names,
        ]
        df.insert(0, "t", ts)
        return df

    def save_summary_and_print(
        self,
        save_dir: epath.Path,
        aug_train_loss: float,
        aug_val_loss: float,
        grad_norm: float,
        elapsed_time: float,
    ):
        """
        Compute predictions for all training experiments and the validation experiment,
        and save artifacts to `save_dir` (CSV only):
        - `all-predictions.csv` with columns: `process_index`, `process_name`, `t`,
            `S_pred`, `X_pred`, `P_pred`, `qs_pred`, `ratio_growth`, `ratio_product`,
            `ratio_maintenance`
        - `all-predictions-smooth.csv` with the same prediction columns as above but
            evaluated on `SMOOTH_PREDICTION_POINTS` evenly spaced time points between
            the first and last measured timestamps
        - `measured.csv` with columns: `process_index`, `process_name`, `t`, `S`, `X`,
            `P`
        - `per-process-losses.csv` with mean and per-variable losses
        """
        # ensure save directory exists
        save_dir.mkdir(parents=True, exist_ok=True)

        # precompute predictions and losses for all experiments and collect CSV rows
        pred_dfs = []
        smooth_pred_dfs = []
        losses_rows = []

        for exp_idx, sample_arr in enumerate(self.measured_data):
            ts = sample_arr[:, 0]
            y_true = sample_arr[:, 1:]

            state_vars, controls, ode_params = predict(
                model=self.ODE_model,
                ts=ts,
                y0=y_true[0],
                experiment_idx=jnp.asarray(exp_idx, dtype=jnp.int32),
                save_all=True,
                max_steps=self.config.training.dfx_max_steps,
            )

            # get predictions for CSV and add true values
            df_rows = self.create_summary_df(ts, state_vars, controls, ode_params)
            for var, true_var in zip(self.config.metadata.state_var_names, y_true.T):
                df_rows.insert(df_rows.shape[1], f"true_{var}", true_var)
            # add process index and name
            df_rows["process_index"] = exp_idx
            df_rows["process_name"] = self.experiment_names[exp_idx]

            pred_dfs.append(df_rows)

            # smooth predictions on evenly spaced time points
            ts_smooth = jnp.linspace(
                ts[0], ts[-1], self.config.training.smooth_prediction_points
            )

            (state_vars_smooth, controls_smooth, ode_params_smooth) = predict(
                model=self.ODE_model,
                ts=ts_smooth,
                y0=y_true[0],
                experiment_idx=jnp.asarray(exp_idx, dtype=jnp.int32),
                max_steps=self.config.training.dfx_max_steps,
                save_all=True,
            )

            df_rows_smooth = self.create_summary_df(
                ts=ts_smooth,
                state_vars=state_vars_smooth,
                controls=controls_smooth,
                ode_params=ode_params_smooth,
            )
            # add process index and name
            df_rows_smooth["process_index"] = exp_idx
            df_rows_smooth["process_name"] = self.experiment_names[exp_idx]
            smooth_pred_dfs.append(df_rows_smooth)

            # add row for losses CSV (per process)
            per_var_losses = jax.vmap(LOSS_FN, in_axes=(1, 1))(state_vars, y_true)
            loss_mean = jnp.mean(per_var_losses)
            losses_rows.append(
                {
                    "n_samples": len(ts),
                    "process_index": int(exp_idx),
                    "process_name": self.experiment_names[exp_idx],
                    "loss_mean": float(loss_mean),
                    **{
                        f"loss_{var}": float(var_loss)
                        for var, var_loss in zip(
                            self.config.metadata.state_var_names, per_var_losses
                        )
                    },
                }
            )

        # combine into dataframes
        all_preds_df = pd.concat(pred_dfs, ignore_index=True)
        smooth_preds_df = pd.concat(smooth_pred_dfs, ignore_index=True)
        losses_df = pd.DataFrame(losses_rows)

        # save predictions CSV
        all_preds_df.to_csv(save_dir / "all-predictions.csv", index=False)
        smooth_preds_df.to_csv(save_dir / "all-predictions-smooth.csv", index=False)

        # save per-process losses CSV
        losses_df = losses_df.sort_values("process_index")
        losses_df.to_csv(save_dir / "per-process-losses.csv", index=False)

        # compute measured-data losses for train/val splits from the per-process summary
        validation_index = self.config.fold.validation_index
        train_losses = losses_df.query("process_index != @validation_index")
        measured_train_loss = (
            train_losses.eval("loss_mean * n_samples").sum()
            / train_losses.eval("n_samples").sum()
        )

        measured_val_loss = losses_df.query("process_index == @validation_index")[
            "loss_mean"
        ].squeeze()

        # write a compact CSV with the four aggregate losses for this epoch (alongside
        # the original checkpoint path and elapsed time)
        summary = {
            "epoch": int(self.total_epoch),
            "orig_ckpt_path": str(self.orig_ckpt_path),
            "elapsed_time": f"{elapsed_time}",
            "train_loss": float(aug_train_loss),
            "val_loss": float(aug_val_loss),
            "measured_train_loss": measured_train_loss,
            "measured_val_loss": measured_val_loss,
            "validation_index": int(validation_index),
            "grad_norm": float(grad_norm),
        }

        summary_df = pd.DataFrame([summary])
        summary_df.to_csv(save_dir / "summary.csv", index=False)

        # print the summary to the console
        print(
            " | ".join(
                [
                    f"Epoch {self.total_epoch}",
                    f"Train Loss (aug): {aug_train_loss:.4f}",
                    f"Val. Loss (aug): {aug_val_loss:.4f}",
                    f"Train Loss (meas): {measured_train_loss:.4f}",
                    f"Val. Loss (meas): {measured_val_loss:.4f}",
                    f"Time: {elapsed_time:.2f}s",
                ]
            ),
            flush=True,
        )


@eqx.filter_jit
def predict(
    model: HybridWrapper,
    *,
    ts: Float[Array, " n_points"],
    y0: Float[Array, " n_vars"],
    experiment_idx: Int[Array, ""],
    max_steps: int,
    save_all: bool,
) -> (
    # output type depends on `save_all`
    Float[Array, " n_points n_vars"]
    | tuple[
        Float[Array, " n_points n_vars"],
        Float[Array, " n_points n_vars"],
        Float[Array, " n_points n_vars"],
    ]
):
    shifted_ts = ts - ts[0]
    solution = model(
        ts=shifted_ts,
        y0=y0,
        exp_index=experiment_idx,
        max_steps=max_steps,
        save_all=save_all,
    )
    return solution.ys


def pred_and_loss(
    model: HybridWrapper,
    *,
    sample_arr: Float[Array, " n_points n_vars"],
    experiment_idx: Int[Array, ""],
    max_steps: int,
) -> Float[Array, " n_vars-1"]:
    y_true = sample_arr[:, 1:]
    ts = sample_arr[:, 0]
    y0 = sample_arr[0, 1:]

    y_pred = predict(
        model=model,
        ts=ts,
        y0=y0,
        experiment_idx=jnp.asarray(experiment_idx, dtype=jnp.int32),
        max_steps=max_steps,
        save_all=False,
    )

    # calculate the loss for each column (variable) of `pred_vars` and `true_vars`
    per_variable_loss = jax.vmap(LOSS_FN, in_axes=(1, 1))(y_pred, y_true)

    return per_variable_loss


@eqx.filter_jit
def batched_loss(
    model_params: HybridWrapper,
    model_static: HybridWrapper,
    *,
    batch_arr: Float[Array, "batch_samples n_points 4"],
    batch_exp_indices: Int[Array, " batch_samples"],
    max_steps: int,
):
    """
    Compute the loss for a batch of samples across multiple experiments. If
    `n_samples` is 0 or negative, it runs one random sample per experiment (covering
    all processes). Otherwise, it samples `n_samples` random samples (with
    replacement) from the set of processes.

    Returns:
        mean_loss: scalar mean over sampled losses (loss_arr, proc_indices):
            loss_arr shape (processes, variables) if n_samples <= 0 (ordered by
            process index) else shape (n_samples, variables) corresponding to
            sampled proc_indices
    """
    # combine model (we're inside the grad boundary now)
    model = eqx.combine(model_params, model_static)

    # get loss for each sample (TODO: would we have better compilation times without
    # this extra function?)
    def _single_sample_loss(sample_arr, exp_idx):
        return pred_and_loss(
            model=model,
            sample_arr=sample_arr,
            experiment_idx=jnp.asarray(exp_idx, dtype=jnp.int32),
            max_steps=max_steps,
        )

    loss_arr: Float[Array, " batch_samples 3"] = jax.vmap(_single_sample_loss)(
        batch_arr, batch_exp_indices
    )

    # return the mean loss alongside the array of unscaled losses and the array of
    # processes used (for logging); NOTE: we need `has_aux=True` with
    # `eqx.filter_value_and_grad` when using a function that returns multiple values
    return loss_arr.mean(), loss_arr


@eqx.filter_jit
def make_step(
    model_params: HybridWrapper,
    model_static: HybridWrapper,
    *,
    optimizer: optax.GradientTransformation,
    opt_state: optax.OptState,
    batch_arr: Float[Array, "batch_samples n_points 4"],
    batch_exp_indices: Int[Array, " batch_samples"],
    max_steps: int,
):
    """
    Performs a single optimization step. Returns updated model/opt_state plus mean_loss,
    loss_arr, proc_indices. See `batched_loss` for shapes.
    """
    (mean_loss, loss_arr), grads = eqx.filter_value_and_grad(
        batched_loss, has_aux=True
    )(
        model_params,
        model_static,
        batch_arr=batch_arr,
        batch_exp_indices=batch_exp_indices,
        max_steps=max_steps,
    )

    # calculate grad norm for logging
    grad_norm = optax.global_norm(grads)

    updates, new_opt_state = optimizer.update(grads, opt_state, model_params)
    updated_params = eqx.apply_updates(model_params, updates)

    return updated_params, new_opt_state, mean_loss, loss_arr, grad_norm


def get_validation_loss(
    model_params: HybridWrapper,
    model_static: HybridWrapper,
    *,
    val_dataloader: DataLoader[
        tuple[Float[Array, "batch_samples n_points 4"], Int[Array, " batch_samples"]]
    ],
    max_steps: int,
):
    summed_loss = 0
    n_samples = 0
    for batch_arr, batch_exp_indices in val_dataloader:
        batch_mean_loss, _batch_loss_arr = batched_loss(
            model_params=model_params,
            model_static=model_static,
            batch_arr=batch_arr,
            batch_exp_indices=batch_exp_indices,
            max_steps=max_steps,
        )
        # add to the total loss and total number of samples
        n_batch_samples = len(batch_exp_indices)
        summed_loss += batch_mean_loss * n_batch_samples
        n_samples += n_batch_samples
    return summed_loss / n_samples


def ensure_2d_with_columns(arr: Float[Array, " n_points ..."]):
    arr = jnp.atleast_2d(arr)
    if arr.shape[0] == 1:
        arr = arr.T
    return arr


def find_checkpoint(ckpt_path, sub_dir=None):
    """Looks for `ckpt_path` and for `sub_dir/ckpt_path` if it does not exist."""
    orig_path_str = str(ckpt_path)
    ckpt_path = epath.Path(ckpt_path)
    if not ckpt_path.exists():
        # try after adding `orbax_checkpoints_with_plots/` to the path
        if sub_dir is not None:
            ckpt_path = epath.Path(sub_dir) / ckpt_path
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint path '{orig_path_str}' does not exist."
            )
    return ckpt_path.resolve()

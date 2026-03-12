import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback

from etils import epath
import jax
import jax.numpy as jnp
import optax

from config import load_config, FoldConfig
import custom
from wrapper import HybridWrapper
import parse_data
import train_utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="train HybridWrapper using leave-one-out cross-validation"
    )

    parser.add_argument(
        "--config-path",
        "-c",
        type=str,
        required=True,
        help="path to config JSON file",
    )

    parser.add_argument(
        "--overwrite",
        "-o",
        action="store_true",
        default=False,
        help="delete fold directories if they already exist",
    )

    return parser.parse_args()


def setup_environment(config) -> None:
    """Setup CUDA environment variables before JAX computations."""
    os.environ["CUDA_VISIBLE_DEVICES"] = config.runtime.cuda_visible_devices
    if config.runtime.cuda_visible_devices:
        os.environ["JAX_PLATFORMS"] = "gpu"
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
    if config.runtime.enable_f64:
        jax.config.update("jax_enable_x64", True)
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


def _timed(label: str, val_idx: int):
    """Context manager that prints elapsed time for a labeled setup step."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        t0 = time.time()
        yield
        print(f"[fold {val_idx:03d}] {label}: {time.time() - t0:.2f}s", flush=True)

    return _ctx()


def _run_fold(fold_payload: dict) -> dict:
    """Train a single LOO fold in a worker process."""
    # unpack the payload
    config = fold_payload["config"]
    key = fold_payload["key"]
    val_idx = config.fold.validation_index
    ckpt_dir = config.fold.ckpt_dir

    # save the config to the checkpoint directory
    config.save(ckpt_dir / "config.json")

    setup_environment(config)

    key, model_key = jax.random.split(key)

    with _timed("load_ctrl_splines_from_hdf5", val_idx):
        control_splines = parse_data.load_ctrl_splines_from_hdf5(
            config.paths.ctrl_splines_path,
            g_cf_per_exp=config.custom["g_cf_per_exp"],
        )
    experiment_names = list(control_splines.experiment_names)

    with _timed("extract_raw_df (offline)", val_idx):
        offline_df = parse_data.extract_raw_df(
            config.paths.ctrl_splines_path,
            experiment_names,
            ("G", "X", "P"),
            ("S", "X", "P"),
        )
    with _timed("extract_raw_df (online)", val_idx):
        online_df = parse_data.extract_raw_df(
            config.paths.ctrl_splines_path,
            experiment_names,
            ("T",),
        )
    parsed_data = parse_data.ParsedData(
        offline=offline_df,
        online=online_df,
        processes=experiment_names,
    )

    with _timed("model/wrapper construction", val_idx):
        model = custom.Model(config=config, parsed_data=parsed_data, key=model_key)
        preprocessor = custom.PreProcessor(config=config, parsed_data=parsed_data)
        postprocessor = custom.PostProcessor(config=config, parsed_data=parsed_data)
        rhs = custom.RHS()

        wrapper = HybridWrapper(
            model=model,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            ode_rhs=rhs,
            all_ctrl_interps=control_splines,
            per_process_args=custom.PerProcessArgs(
                config=config, parsed_data=parsed_data
            ),
            train_initial_states=config.training.train_initial_states,
        )

    offline_df = offline_df.set_index("process")
    measured_data = tuple(
        [
            jnp.asarray(
                offline_df.loc[exp_name][["t", *config.metadata.state_var_names]]
            )
            for exp_name in experiment_names
        ]
    )

    optimizer = optax.adamw(
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    if config.training.grad_norm_clip > 0:
        optimizer = optax.chain(
            optimizer,
            optax.clip_by_global_norm(config.training.grad_norm_clip),
        )

    with _timed("Trainer.__init__ (dataloader setup)", val_idx):
        trainer = train_utils.Trainer(
            ODE_model=wrapper,
            measured_data=measured_data,
            optimizer=optimizer,
            config=config,
        )

    print(f"[fold {val_idx:03d}] Starting training", flush=True)
    trainer.train()
    print(f"[fold {val_idx:03d}] Training completed", flush=True)

    return {
        "validation_index": val_idx,
        "success": True,
        "error": None,
        "error_log_file": None,
    }


def run_fold(fold_payload: dict) -> dict:
    val_idx = fold_payload["config"].fold.validation_index
    ckpt_dir = fold_payload["config"].fold.ckpt_dir
    try:
        return _run_fold(fold_payload)
    except Exception as e:
        err_log_file = ckpt_dir / "error.log"
        with open(err_log_file, "w") as f:
            traceback.print_exc(file=f)
        return {
            "validation_index": val_idx,
            "success": False,
            "error": str(e),
            "error_log_file": err_log_file,
        }


def main() -> None:
    args = parse_args()

    config = load_config(args.config_path)
    if not config.paths.augmented_data_path.exists():
        raise FileNotFoundError(
            "augmented_data_path does not exist: "
            f"{config.paths.augmented_data_path}. "
            "Run augment-data.py first or update config.json."
        )
    if not config.paths.augmented_data_path.is_file():
        raise ValueError(
            "augmented_data_path is not a file: "
            f"{config.paths.augmented_data_path}"
        )

    ctrl_splines = parse_data.load_ctrl_splines_from_hdf5(
        config.paths.ctrl_splines_path, g_cf_per_exp=config.custom["g_cf_per_exp"]
    )
    experiment_names = list(ctrl_splines.experiment_names)
    num_folds = len(experiment_names)

    num_workers = config.training.num_cpus
    num_workers = min(num_workers, num_folds)

    print(
        f"LOO cross-validation with {num_folds} folds using {num_workers} worker(s)",
    )

    key = jax.random.PRNGKey(config.training.seed)
    fold_keys = jax.random.split(key, num_folds)

    base_save_dir = epath.Path(config.paths.save_ckpt_dir).resolve()

    fold_ckpt_dirs = [base_save_dir / f"fold-{idx:03d}" for idx in range(num_folds)]

    if not args.overwrite:
        existing_dirs = [str(d) for d in fold_ckpt_dirs if d.exists()]
        if existing_dirs:
            raise ValueError(
                f"Fold directories ({existing_dirs}) already exist "
                "and `--overwrite` not set"
            )
    else:
        for fold_dir in fold_ckpt_dirs:
            if fold_dir.exists():
                print(f"Removing existing {fold_dir}")
                fold_dir.rmtree()

    # create the checkpoint directories
    for fold_dir in fold_ckpt_dirs:
        fold_dir.mkdir(parents=True)

    # save the config to the base checkpoint directory
    config.save(base_save_dir / "config.json")

    fold_payloads = [
        {
            "config": config.model_copy(
                update={
                    "fold": FoldConfig(
                        validation_index=fold_idx, ckpt_dir=fold_ckpt_dirs[fold_idx]
                    )
                }
            ),
            "key": fold_keys[fold_idx],
        }
        for fold_idx in range(num_folds)
    ]

    print(f"Launching worker pool with {num_workers} processes")

    results = (
        mp.get_context("spawn")
        .Pool(num_workers)
        .imap_unordered(run_fold, fold_payloads)
    )

    failed_folds = [r for r in results if not r["success"]]
    if failed_folds:
        print(f"\n{len(failed_folds)} fold(s) failed:")
        for result in failed_folds:
            print(
                f"\tfold {result['validation_index']}:\n\t\t{result['error']}"
                f"\n\t\tError log: {result['error_log_file']}",
            )
        sys.exit(1)
    else:
        print(f"\nAll {num_folds} folds completed successfully")


if __name__ == "__main__":
    main()

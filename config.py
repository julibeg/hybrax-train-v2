from __future__ import annotations

import json
from typing import Annotated, Callable, Literal

from etils import epath
from pydantic import BaseModel, Field, field_validator, BeforeValidator


def path_validator(name: str, is_dir: bool, required: bool = True) -> Callable:
    """Return function that checks the path type and whether it exists."""

    def validate(path: str | None) -> epath.Path | None:
        if path is None:
            if required:
                raise ValueError(f"{name} path is required")
            return None
        path = epath.Path(path)
        if not path.exists():
            raise ValueError(f"{name} path '{path}' does not exist")
        if is_dir and not path.is_dir():
            raise ValueError(f"{name} path '{path}' is not a directory")
        if not is_dir and not path.is_file():
            raise ValueError(f"{name} path '{path}' is not a file")
        return path

    return validate


class FoldConfig(BaseModel):
    """Per-fold configuration."""

    validation_index: int = Field(
        ...,
        description="index of validation experiment (0-indexed)",
        ge=0,
    )
    ckpt_dir: epath.Path = Field(
        ...,
        description="directory to save checkpoints",
    )


class PathsConfig(BaseModel):
    """File/directory paths for data and outputs."""

    # file that must exist
    parsed_data_path: Annotated[
        epath.Path, BeforeValidator(path_validator(name="parsed data", is_dir=False))
    ] = Field(
        ...,
        description=(
            "path to parsed data HDF5 file (contains linear controls, splines, etc.)"
        ),
    )
    ctrl_splines_path: Annotated[
        epath.Path | None,
        BeforeValidator(path_validator(name="ctrl splines", is_dir=False, required=False)),
    ] = Field(
        default=None,
        description="path to preprocessed control splines HDF5 (processed-v1.h5)",
    )
    # output file path (may not exist yet when running augment-data.py)
    augmented_data_path: epath.Path = Field(
        ...,
        description="path to augmented data HDF5 file",
    )
    # path that does not have to exist yet
    save_ckpt_dir: epath.Path = Field(
        ...,
        description="directory to save checkpoints",
    )
    # optional path; if provided, must exist and be a directory
    load_ckpt_path: Annotated[
        epath.Path,
        BeforeValidator(path_validator(name="checkpoint", is_dir=True, required=False)),
    ] = Field(
        default=None,
        description="path to checkpoint directory to load (optional)",
    )


class TrainingConfig(BaseModel):
    """Training hyperparameters and framework settings."""

    epochs: int = Field(
        default=100,
        description="number of training epochs",
        gt=0,
    )
    num_cpus: int | None = Field(
        default=1,
        description="number of CPU cores for parallel fold execution (one per fold)",
        gt=0,
    )
    save_every: int = Field(
        default=1,
        description="save checkpoint every N epochs (0 disables saving)",
        ge=0,
    )
    batch_size: int = Field(
        default=32,
        description="batch size for training",
        gt=0,
    )
    learning_rate: float = Field(
        default=1e-3,
        description="optimizer learning rate",
        gt=0.0,
    )
    weight_decay: float = Field(
        default=0.0,
        description="weight decay coefficient (0 disables weight decay)",
        ge=0.0,
    )
    grad_norm_clip: float = Field(
        default=1e3,
        description="gradient norm clip value (0 disables clipping)",
        ge=0.0,
    )
    seed: int = Field(
        default=0,
        description="random seed for JAX PRNGKey",
        ge=0,
    )
    scale_inputs: Literal["none", "mean_only", "standard"] = Field(
        default="none",
        description="input scaling method",
    )
    train_initial_states: bool = Field(
        default=False,
        description="if True, initial hidden/cell states are trainable (for RNNs)",
    )
    smooth_prediction_points: int = Field(
        default=100,
        description="number of points for smooth prediction CSV during checkpointing",
        gt=0,
    )
    dfx_max_steps: int = Field(
        default=100000,
        description="maximum number of steps for diffrax solver",
        gt=0,
    )
    data_dtype: str = Field(
        default="float32",
        description="dtype used by the training and validation dataloaders",
    )
    process_index_dtype: str = Field(
        default="int32",
        description=(
            "dtype used for the process index in "
            "the training and validation dataloaders"
        ),
    )


class MetadataConfig(BaseModel):
    """Metadata for the ODE system (must match your custom implementation)."""

    state_var_names: list[str] = Field(
        ...,
        description="names of state variables",
    )
    control_names: list[str] = Field(
        ...,
        description="names of control variables",
    )
    ode_param_names: list[str] = Field(
        ...,
        description="names of ODE parameters predicted by the model",
    )

    @field_validator("state_var_names", "control_names", "ode_param_names")
    @classmethod
    def validate_names_non_empty(cls, v: list[str]) -> list[str]:
        """validate that variable name lists are non-empty"""
        if not v:
            raise ValueError("variable name lists must be non-empty")
        return v


class RuntimeConfig(BaseModel):
    """JAX and hardware configuration."""

    cuda_visible_devices: str = Field(
        default="",
        description="CUDA_VISIBLE_DEVICES value (empty string for CPU)",
    )
    enable_f64: bool = Field(
        default=False,
        description="enable JAX float64 computations",
    )


class AugmentationConfig(BaseModel):
    """Configuration for the data augmentation script (augment-data.py)."""

    state_h5_var_names: list[str] = Field(
        ...,
        description=(
            "H5 dataset names of the state variable splines in the input file "
            "(one entry per variable, must match the H5 structure)"
        ),
    )
    var_names: list[str] = Field(
        ...,
        description=(
            "output column names written to the augmented HDF5 "
            "(must be the same length as state_h5_var_names)"
        ),
    )
    err_std_scale_factors: list[float] = Field(
        default_factory=lambda: [1.0],
        description=(
            "multiplicative scale factors applied to the per-variable residual std "
            "before adding noise (one float per variable; use >1 to inflate noise)"
        ),
    )
    noise_model: Literal["add", "mult"] = Field(
        default="mult",
        description=(
            "'add' for additive Gaussian noise, "
            "'mult' for log-normal (multiplicative) noise"
        ),
    )
    n_traces_per_exp: int = Field(
        default=200,
        description="number of simulated traces generated per experiment",
        gt=0,
    )
    n_time_points_per_trace: int = Field(
        default=100,
        description="number of randomly sampled time points per trace",
        gt=0,
    )
    p_truncated_sample: float = Field(
        default=0.5,
        description="probability that a sampled trace covers only a sub-window of the experiment",
        ge=0.0,
        le=1.0,
    )
    truncate_end_only: bool = Field(
        default=False,
        description=(
            "if True, truncated traces always start at t=0 and end at a random time; "
            "if False, both start and end are randomised"
        ),
    )
    min_window_fraction: float = Field(
        default=0.3,
        description="minimum window length expressed as a fraction of total experiment duration",
        gt=0.0,
        le=1.0,
    )
    clip_at_zero: bool = Field(
        default=True,
        description="if True, simulated values are clipped at 0",
    )
    max_cpus: int | None = Field(
        default=None,
        description=(
            "maximum number of worker processes for parallel simulation "
            "(None defaults to half of the available logical CPUs)"
        ),
    )
    mask_zero_measurements: bool = Field(
        default=False,
        description=(
            "if True, measurements equal to exactly 0 are excluded from the "
            "residual-std estimation (useful when zeros indicate missing data)"
        ),
    )

    @field_validator("var_names")
    @classmethod
    def validate_var_names_length(cls, v: list[str], info) -> list[str]:
        """Ensure var_names has the same length as state_h5_var_names."""
        state_names = info.data.get("state_h5_var_names")
        if state_names is not None and len(v) != len(state_names):
            raise ValueError(
                f"var_names length ({len(v)}) must match "
                f"state_h5_var_names length ({len(state_names)})"
            )
        return v

    @field_validator("err_std_scale_factors")
    @classmethod
    def validate_scale_factors_length(cls, v: list[float], info) -> list[float]:
        """If provided (non-default), ensure length matches state_h5_var_names."""
        state_names = info.data.get("state_h5_var_names")
        if state_names is not None and len(v) != len(state_names):
            raise ValueError(
                f"err_std_scale_factors length ({len(v)}) must match "
                f"state_h5_var_names length ({len(state_names)})"
            )
        return v


class Config(BaseModel):
    """Top-level config combining all categories."""

    # `fold` is `None` per default and is set before cross-validation
    fold: FoldConfig | None = None
    paths: PathsConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    metadata: MetadataConfig
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    augmentation: AugmentationConfig | None = Field(
        default=None,
        description="settings for the data augmentation script (augment-data.py)",
    )
    custom: dict = Field(
        default_factory=dict,
        description=(
            "custom parameters specific to user implementation "
            "(e.g., model_type, hidden_sizes, Y_XS, Y_PS)"
        ),
    )

    def to_dict(self) -> dict:
        """Convert config to a nested dictionary."""
        return self.model_dump()

    def to_flat_dict(self) -> dict[str, any]:
        """Convert config to a flat dictionary with dot-separated keys."""
        result = {}
        for category_name, category_value in self.model_dump().items():
            if isinstance(category_value, dict):
                for key, value in category_value.items():
                    result[f"{category_name}.{key}"] = value
            else:
                result[category_name] = category_value
        return result

    def save(self, path: str | epath.Path) -> None:
        """Save config to a JSON file."""
        path = epath.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            f.write(self.model_dump_json(indent=2))

    @classmethod
    def from_dict(cls, config_dict: dict) -> Config:
        """Create config from a dictionary."""
        return cls(**config_dict)

    def copy(self) -> Config:
        """Create a deep copy of the config."""
        return self.model_copy(deep=True)


def load_config(path: str | epath.Path) -> Config:
    """
    Load config from a JSON file.

    The JSON file should contain a nested structure matching the Config schema. Any
    missing fields will use their default values.

    Args:
            path: path to the JSON config file

    Returns:
            Config object with values from JSON merged with defaults
    """
    path = epath.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")

    with path.open("r") as f:
        config_dict = json.load(f)

    return Config.from_dict(config_dict)


def create_default_config_template(
    parsed_data_path: str,
    augmented_data_path: str,
    save_ckpt_dir: str,
    state_var_names: list[str],
    control_names: list[str],
    ode_param_names: list[str],
    custom_params: dict | None = None,
) -> Config:
    # TODO: this was used for testing temporarily; remove (or expand tests so that it's
    # needed again)
    """
    Create a Config object with framework defaults and user-provided metadata.

    Args:
            parsed_data_path: path to parsed data HDF5 file
            augmented_data_path: path to augmented data HDF5 file
            save_ckpt_dir: directory to save checkpoints
            state_var_names: names of state variables
            control_names: names of control variables
            ode_param_names: names of ODE parameters predicted by the model
            custom_params: custom parameters for user implementation (e.g., model_type,
                    hidden_sizes, Y_XS, Y_PS)

    Returns:
            Config object with framework defaults and user-provided values
    """
    return Config(
        paths=PathsConfig(
            parsed_data_path=parsed_data_path,
            augmented_data_path=augmented_data_path,
            save_ckpt_dir=save_ckpt_dir,
        ),
        metadata=MetadataConfig(
            state_var_names=state_var_names,
            control_names=control_names,
            ode_param_names=ode_param_names,
        ),
        custom=custom_params or {},
    )

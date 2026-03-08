from typing import Any, Sequence
import numpy as np

import h5py
from etils import epath

import jax.numpy as jnp

from torch.utils.data import Dataset, DataLoader


class AugmentedMultiProcessDataset(Dataset):
    def __init__(self, hdf5_path: str | epath.Path):
        self.hdf5_path = hdf5_path

        all_data: list[np.ndarray] = []
        all_exp_indices: list[np.ndarray] = []

        # load data from HDF5 file
        with h5py.File(self.hdf5_path, "r") as h5f:
            self.experiment_names = list(h5f.attrs["proc_names"])
            self.n_experiments = len(self.experiment_names)
            self.var_names = list(h5f.attrs["var_names"])

            # get shape info from first experiment
            first_exp_data = h5f[self.experiment_names[0]]
            self.n_traces_per_exp, self.n_timepoints, self.n_features = (
                first_exp_data.shape
            )
            assert self.n_features == 4, "Expected 4 features"

            # assert that all experiments have the same shape
            for exp_idx, exp_name in enumerate(self.experiment_names):
                exp_data = h5f[exp_name]

                # assert it has the same shape as the first experiment
                assert exp_data.shape == (
                    self.n_traces_per_exp,
                    self.n_timepoints,
                    self.n_features,
                ), (
                    f"Experiment '{exp_name}' has shape {exp_data.shape}, expected "
                    f"({self.n_traces_per_exp}, {self.n_timepoints}, {self.n_features})"
                )
                # append to the list of all data
                all_data.append(exp_data)
                # create array of experiment indices for each trace in this experiment
                exp_indices = np.full(len(exp_data), exp_idx, dtype=np.int64)
                all_exp_indices.append(exp_indices)

            # concatenate all data and indices
            self.all_data = np.concatenate(all_data, axis=0)
            self.all_exp_indices = np.concatenate(all_exp_indices, axis=0)

            # assert that the concatenated data has the correct shape
            assert len(self.all_data) == len(self.all_exp_indices)
            assert self.all_data.shape == (
                self.n_experiments * self.n_traces_per_exp,
                self.n_timepoints,
                self.n_features,
            ), (
                f"all_data has shape {self.all_data.shape}, expected "
                f"({self.n_experiments * self.n_traces_per_exp}, "
                f"{self.n_timepoints}, {self.n_features})"
            )

    def __len__(self) -> int:
        return len(self.all_data)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        # directly index into the concatenated arrays
        trace_data = self.all_data[idx]
        exp_idx = self.all_exp_indices[idx]

        return trace_data, exp_idx


class FilteredDataset(Dataset):
    """A dataset that filters another dataset based on experiment indices."""

    def __init__(
        self, base_dataset: AugmentedMultiProcessDataset, include_exp_indices: set[int]
    ):
        self.base_dataset = base_dataset
        self.include_exp_indices = include_exp_indices

        self.n_experiments = len(include_exp_indices)
        self.experiment_names = [
            self.base_dataset.experiment_names[i] for i in include_exp_indices
        ]

        # find indices that belong to the included experiments
        self.filtered_indices = [
            i
            for i, exp_idx in enumerate(base_dataset.all_exp_indices)
            if exp_idx in include_exp_indices
        ]

        assert (
            len(self.filtered_indices)
            == self.n_experiments * self.base_dataset.n_traces_per_exp
        ), (
            f"Filtered dataset has {len(self.filtered_indices)} samples, expected "
            f"{self.n_experiments * self.base_dataset.n_traces_per_exp}"
        )

    def __len__(self) -> int:
        return len(self.filtered_indices)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        # map to the original dataset index
        original_idx = self.filtered_indices[idx]
        return self.base_dataset[original_idx]


def create_dataloaders_from_HDF5_file(
    hdf5_path: str | epath.Path,
    validation_exp_indices: int | Sequence[int] | None = None,
    train_dataloader_kwargs: dict[str, Any] | None = None,
    val_dataloader_kwargs: dict[str, Any] | None = None,
    data_dtype: str = "float32",
    process_index_dtype: str = "int32",
) -> tuple[DataLoader, DataLoader | None]:
    """
    Create training and validation dataloaders for leave-one-out cross-validation. If no
    validation indices are provided, returns `None` for the validation dataloader.
    """
    if train_dataloader_kwargs is None:
        train_dataloader_kwargs = {}
    if val_dataloader_kwargs is None:
        val_dataloader_kwargs = {}

    base_dataset = AugmentedMultiProcessDataset(hdf5_path)

    if validation_exp_indices is None:
        # no validation, return full dataset as training
        train_dataloader = DataLoader(
            base_dataset,
            **train_dataloader_kwargs,
        )
        return train_dataloader, None

    if isinstance(validation_exp_indices, int):
        validation_exp_indices = [validation_exp_indices]
    val_indices_set = set(validation_exp_indices)

    # create training dataset (exclude validation experiments)
    all_exp_indices = set(range(base_dataset.n_experiments))
    train_exp_indices = all_exp_indices - val_indices_set
    train_dataset = FilteredDataset(base_dataset, train_exp_indices)

    # create validation dataset (only validation experiments)
    val_dataset = FilteredDataset(base_dataset, val_indices_set)

    # create dataloaders (use a custom collate function to return jax arrays instead of
    # torch tensors)
    def collate_as_jax_arrays(
        batch: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        # unpack into lists of arrays (`exp_indices` then is a list of 0-d arrays
        # containing only one integer)
        arrs, exp_indices = zip(*batch)

        # stack as JAX arrays and return
        arrs = jnp.stack(arrs).astype(data_dtype)
        exp_indices = jnp.stack(exp_indices).astype(process_index_dtype)

        return arrs, exp_indices

    train_dataloader = DataLoader(
        train_dataset,
        collate_fn=collate_as_jax_arrays,
        **train_dataloader_kwargs,
    )
    val_dataloader = DataLoader(
        val_dataset,
        collate_fn=collate_as_jax_arrays,
        **val_dataloader_kwargs,
    )

    return train_dataloader, val_dataloader

"""Pytorch lightning datamodules for loading pre-saved samples and predictions."""

import os
from glob import glob
from typing import override

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from numpy.typing import NDArray
from ocf_data_sampler.common.time_utils import get_posix_timestamp, minutes
from ocf_data_sampler.config import PVNetDataConfig
from ocf_data_sampler.datasets import PVNetConcurrentDataset, TensorBatch
from ocf_data_sampler.load import open_generation, open_locations
from ocf_data_sampler.transforms import calculate_azimuth_and_elevation
from torch.utils.data import DataLoader, Dataset, Subset, default_collate

from pvnet_summation.types import SumNumpySample


def construct_sample(
    pvnet_inputs: TensorBatch,
    valid_times: NDArray[np.datetime64],
    relative_capacities: NDArray[np.float32],
    target: NDArray[np.float32] | None,
    longitude: float,
    latitude: float,
) -> SumNumpySample:
    """Construct an input sample for the summation model

    Args:
        pvnet_inputs: The PVNet batch for all locations
        valid_times: An array of valid-times for the forecast
        relative_capacities: Capacities of all locations at each valid time, normalised by the
            total capacity at that time
        target: The target national outturn. This is only needed during training.
        longitude: The longitude of the national centroid
        latitude: The latitude of the national centroid
    """

    azimuth, elevation = calculate_azimuth_and_elevation(valid_times, longitude, latitude)

    sample: SumNumpySample = {
        "pvnet_inputs": pvnet_inputs,
        "valid_times": get_posix_timestamp(valid_times),
        "relative_capacity": relative_capacities,
        "azimuth": azimuth.astype(np.float32) / 360,
        "elevation": elevation.astype(np.float32) / 180 + 0.5,
    }

    if target is not None:
        sample["target"] = target
    return sample


class StreamedDataset(PVNetConcurrentDataset):
    """A torch dataset for creating concurrent PVNet inputs and national targets."""

    def __init__(
        self,
        config: str | PVNetDataConfig,
        national_location_csv_path: str,
        time_periods: list[tuple[str | None, str | None]] | None = None,
        *,
        seed: int | None = None,
    ) -> None:
        """A torch dataset for creating concurrent PVNet inputs and national targets.

        Args:
            config: Path to a PVNet data configuration file, or a configuration object. Its
                generation data must also contain the national location.
            national_location_csv_path: Path to a locations CSV containing only the national
                location. Its coordinates are used for the solar position.
            time_periods: Restrict sample t0 times to these (start, end) periods, with inclusive
                starts and exclusive ends. None uses all available times.
            seed: Non-negative seed for the random dropout and NWP delays. If set, each sample gets
                the same dropout and delays every time it is drawn.
        """
        super().__init__(config, time_periods, seed=seed)

        df_national = open_locations(national_location_csv_path)
        if len(df_national) != 1:
            raise ValueError(
                f"The national locations CSV must contain exactly one location, found "
                f"{len(df_national)}"
            )
        self.national_location_id = df_national["location_id"].item()
        self.longitude = df_national["longitude"].item()
        self.latitude = df_national["latitude"].item()

        if self.national_location_id in {loc.id for loc in self.locations}:
            raise ValueError(
                f"The national location '{self.national_location_id}' must not be one of the "
                "PVNet locations"
            )

        generation_config = self.config.generation
        if generation_config is None or generation_config.target is None:
            raise ValueError("The PVNet data config must include a generation target window")

        # The national generation and capacity are assumed to be valid at every sampled valid time
        self.national_data = (
            open_generation(generation_config.zarr_path)
            .sel(location_id=self.national_location_id)
            .astype(np.float32)
        )

        # The valid times of the forecast relative to t0, matching the PVNet generation target
        resolution = generation_config.time_resolution_minutes
        target_window = generation_config.target
        self.target_offsets = minutes(
            list(
                range(
                    target_window.interval_start_minutes,
                    target_window.interval_end_minutes + resolution,
                    resolution,
                )
            )
        )

    def _get_sample(self, t0: np.datetime64) -> SumNumpySample:
        """Generate a concurrent PVNet sample and national target for given init-time.

        Args:
            t0: init-time for sample
        """
        pvnet_inputs = super()._get_sample(t0)

        valid_times = t0 + self.target_offsets

        da_national = self.national_data.sel(time_utc=valid_times)
        national_capacities = da_national.sel(gen_param="capacity_mwp").values

        # Shape: [num_locations, time]
        location_capacities = pvnet_inputs["generation_target_capacity_mwp"].numpy()
        relative_capacities = location_capacities / national_capacities

        target = da_national.sel(gen_param="generation_mw").values / national_capacities

        return construct_sample(
            pvnet_inputs=pvnet_inputs,
            valid_times=valid_times,
            relative_capacities=relative_capacities,
            target=target,
            longitude=self.longitude,
            latitude=self.latitude,
        )

    @override
    def __getitem__(self, idx: int) -> SumNumpySample:
        return super().__getitem__(idx)

    @override
    def get_sample(self, t0: np.datetime64) -> SumNumpySample:
        return super().get_sample(t0)


class StreamedDataModule(LightningDataModule):
    """Datamodule for training pvnet_summation."""

    def __init__(
        self,
        configuration: str,
        national_location_csv_path: str,
        train_period: list[tuple[str | None, str | None]] | None = None,
        val_period: list[tuple[str | None, str | None]] | None = None,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        persistent_workers: bool = False,
        seed: int | None = None,
        dataset_pickle_dir: str | None = None,
    ):
        """Datamodule for creating concurrent PVNet inputs and national targets.

        Args:
            configuration: Path to ocf-data-sampler configuration file.
            national_location_csv_path: Path to a locations CSV containing only the national
                location.
            train_period: Time period filters for train dataloader as list of (start, end) tuples.
            val_period: Time period filters for val dataloader as list of (start, end) tuples.
            num_workers: Number of workers to use in multiprocess batch loading.
            prefetch_factor: Number of data will be prefetched at the end of each worker process.
            persistent_workers: If True, the data loader will not shut down the worker processes
                after a dataset has been consumed once. This allows to maintain the workers Dataset
                instances alive.
            seed: Random seed used to shuffle the val dataset and to fix its dropout and NWP
                delays.
            dataset_pickle_dir: Directory in which the val and train set will be presaved as
                pickle objects. Setting this speeds up instantiation of multiple workers a lot.
        """
        super().__init__()
        self.configuration = configuration
        self.national_location_csv_path = national_location_csv_path
        self.train_period = train_period
        self.val_period = val_period
        self.seed = seed
        self.dataset_pickle_dir = dataset_pickle_dir

        self._dataloader_kwargs = {
            "batch_size": None,
            "batch_sampler": None,
            "num_workers": num_workers,
            "collate_fn": None,
            "pin_memory": False,
            "drop_last": False,
            "timeout": 0,
            "worker_init_fn": None,
            "prefetch_factor": prefetch_factor,
            "persistent_workers": persistent_workers,
            "multiprocessing_context": "forkserver" if num_workers > 0 else None,
        }

    def setup(self, stage: str | None = None):
        """Called once to prepare the datasets."""

        # This logic runs only once at the start of training, therefore the val dataset is only
        # shuffled once
        if self.dataset_pickle_dir is not None:
            os.makedirs(self.dataset_pickle_dir, exist_ok=True)

            train_dataset_path = f"{self.dataset_pickle_dir}/train_dataset.pkl"
            val_dataset_path = f"{self.dataset_pickle_dir}/val_dataset.pkl"

            # For safety, these pickled datasets cannot be overwritten.
            # See: https://github.com/openclimatefix/pvnet/pull/445
            for path in [train_dataset_path, val_dataset_path]:
                if os.path.exists(path):
                    raise FileExistsError(
                        f"The pickled dataset path '{path}' already exists. Make sure that "
                        "this can be safely deleted (i.e. not currently being used by any "
                        "training run) and delete it manually. Else change the "
                        "`dataset_pickle_dir` to a different directory."
                    )

        # Prepare the train dataset
        self.train_dataset = StreamedDataset(
            self.configuration,
            self.national_location_csv_path,
            time_periods=self.train_period,
        )

        # Prepare and pre-shuffle the val dataset and set seed for reproducibility
        val_dataset = StreamedDataset(
            self.configuration,
            self.national_location_csv_path,
            time_periods=self.val_period,
            seed=self.seed,
        )
        shuffled_indices = np.random.default_rng(seed=self.seed).permutation(len(val_dataset))
        self.val_dataset = Subset(val_dataset, shuffled_indices)

        if self.dataset_pickle_dir is not None:
            self.train_dataset.presave_pickle(train_dataset_path)
            val_dataset.presave_pickle(val_dataset_path)

    def teardown(self, stage: str | None = None) -> None:
        """Clean up the pickled datasets"""
        if self.dataset_pickle_dir is not None:
            for filename in ["val_dataset.pkl", "train_dataset.pkl"]:
                filepath = f"{self.dataset_pickle_dir}/{filename}"
                if os.path.exists(filepath):
                    os.remove(filepath)

    def train_dataloader(self, shuffle: bool = False) -> DataLoader:
        """Construct train dataloader"""
        return DataLoader(self.train_dataset, shuffle=shuffle, **self._dataloader_kwargs)

    def val_dataloader(self, shuffle: bool = False) -> DataLoader:
        """Construct val dataloader"""
        return DataLoader(self.val_dataset, shuffle=shuffle, **self._dataloader_kwargs)


class PresavedDataset(Dataset):
    """Dataset for loading pre-saved PVNet predictions from disk"""

    def __init__(self, sample_dir: str):
        """Dataset for loading pre-saved PVNet predictions from disk.

        Args:
            sample_dir: The directory containing the saved samples
        """
        self.sample_filepaths = sorted(glob(f"{sample_dir}/*.pt"))

    def __len__(self) -> int:
        return len(self.sample_filepaths)

    def __getitem__(self, idx: int) -> dict:
        return torch.load(self.sample_filepaths[idx], weights_only=True)


class PresavedDataModule(LightningDataModule):
    """Datamodule for loading pre-saved PVNet predictions."""

    def __init__(
        self,
        sample_dir: str,
        batch_size: int = 16,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        persistent_workers: bool = False,
    ):
        """Datamodule for loading pre-saved PVNet predictions.

        Args:
            sample_dir: Path to the directory of pre-saved samples.
            batch_size: Batch size.
            num_workers: Number of workers to use in multiprocess batch loading.
            prefetch_factor: Number of data will be prefetched at the end of each worker process.
            persistent_workers: If True, the data loader will not shut down the worker processes
                after a dataset has been consumed once. This allows to maintain the workers Dataset
                instances alive.
        """
        super().__init__()
        self.sample_dir = sample_dir

        self._dataloader_kwargs = {
            "batch_size": batch_size,
            "sampler": None,
            "batch_sampler": None,
            "num_workers": num_workers,
            "collate_fn": None if batch_size is None else default_collate,
            "pin_memory": False,
            "drop_last": False,
            "timeout": 0,
            "worker_init_fn": None,
            "prefetch_factor": prefetch_factor,
            "persistent_workers": persistent_workers,
            "multiprocessing_context": "forkserver" if num_workers > 0 else None,
        }

    def train_dataloader(self, shuffle: bool = True) -> DataLoader:
        """Construct train dataloader"""
        dataset = PresavedDataset(f"{self.sample_dir}/train")
        return DataLoader(dataset, shuffle=shuffle, **self._dataloader_kwargs)

    def val_dataloader(self, shuffle: bool = False) -> DataLoader:
        """Construct val dataloader"""
        dataset = PresavedDataset(f"{self.sample_dir}/val")
        return DataLoader(dataset, shuffle=shuffle, **self._dataloader_kwargs)

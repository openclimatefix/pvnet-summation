"""Datasets and datamodules for creating summation samples and loading pre-saved ones."""

from glob import glob

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from ocf_data_sampler.datasets import PVNetConcurrentDataset, TensorBatch
from ocf_data_sampler.load import open_generation, open_locations
from torch.utils.data import DataLoader, Dataset, default_collate

from pvnet_summation.data.sample import build_sum_inputs
from pvnet_summation.types import SumNumpySample


class SummationDataset(Dataset[tuple[TensorBatch, SumNumpySample]]):
    """A torch dataset for creating concurrent PVNet inputs and national targets.

    Each sample is a pair of the PVNet inputs and the summation inputs with the target.
    """

    def __init__(
        self,
        pvnet_dataset: PVNetConcurrentDataset,
        national_location_csv_path: str,
    ) -> None:
        """A torch dataset for creating concurrent PVNet inputs and national targets.

        Args:
            pvnet_dataset: The concurrent PVNet dataset. Its generation data must also contain the
                national location.
            national_location_csv_path: Path to a locations CSV containing only the national
                location. Its coordinates are used for the solar position.
        """
        self.pvnet_dataset = pvnet_dataset

        df_national = open_locations(national_location_csv_path)
        if len(df_national) != 1:
            raise ValueError(
                f"The national locations CSV must contain exactly one location, found "
                f"{len(df_national)}"
            )
        self.national_location_id = df_national["location_id"].item()
        self.longitude = df_national["longitude"].item()
        self.latitude = df_national["latitude"].item()

        if self.national_location_id in {loc.id for loc in pvnet_dataset.locations}:
            raise ValueError(
                f"The national location '{self.national_location_id}' must not be one of the "
                "PVNet locations"
            )

        generation_config = pvnet_dataset.config.generation
        if generation_config is None or generation_config.target is None:
            raise ValueError("The PVNet data config must include a generation target window")

        # The national generation and capacity are assumed to be valid at every sampled valid time
        self.national_data = (
            open_generation(generation_config.zarr_path)
            .sel(location_id=self.national_location_id)
            .astype(np.float32)
        )

    def __len__(self) -> int:
        return len(self.pvnet_dataset)

    def __getitem__(self, idx: int) -> tuple[TensorBatch, SumNumpySample]:
        pvnet_inputs = self.pvnet_dataset[idx]

        # The PVNet target times are the same for all locations
        valid_times = (
            pvnet_inputs["generation_target_time_utc"][0].numpy().astype("datetime64[s]")
        )

        da_national = self.national_data.sel(time_utc=valid_times)
        national_capacities = da_national.sel(gen_param="capacity_mwp").values

        # Shape: [num_locations, time]
        location_capacities = pvnet_inputs["generation_target_capacity_mwp"].numpy()

        target = da_national.sel(gen_param="generation_mw").values / national_capacities

        sum_inputs = build_sum_inputs(
            valid_times=valid_times,
            location_capacities_mwp=location_capacities,
            national_capacity_mwp=national_capacities,
            longitude=self.longitude,
            latitude=self.latitude,
        )
        return pvnet_inputs, {**sum_inputs, "target": target}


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

    def train_dataloader(self) -> DataLoader:
        """Construct train dataloader"""
        dataset = PresavedDataset(f"{self.sample_dir}/train")
        return DataLoader(dataset, shuffle=True, **self._dataloader_kwargs)

    def val_dataloader(self) -> DataLoader:
        """Construct val dataloader"""
        dataset = PresavedDataset(f"{self.sample_dir}/val")
        return DataLoader(dataset, shuffle=False, **self._dataloader_kwargs)

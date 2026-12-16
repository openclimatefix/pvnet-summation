"""Training"""
import logging
import os
import shutil

import hydra
import numpy as np
import torch
from lightning.fabric import Fabric
from lightning.pytorch import Callback, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import Logger, WandbLogger
from lightning.pytorch.utilities import move_data_to_device
from ocf_data_sampler.config import save_yaml_configuration
from ocf_data_sampler.datasets import PVNetConcurrentDataset
from ocf_data_sampler.load import open_locations
from omegaconf import DictConfig, OmegaConf, open_dict
from pvnet.models import BaseModel as PVNetBaseModel
from pvnet.utils import LOCATIONS_NAME
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from pvnet_summation.data.datamodule import PresavedDataModule, SummationDataset
from pvnet_summation.training.utils import create_pvnet_data_config
from pvnet_summation.utils import (
    DATAMODULE_CONFIG_NAME,
    FULL_CONFIG_NAME,
    MODEL_CONFIG_NAME,
    NATIONAL_LOCATION_NAME,
)

logger = logging.getLogger(__name__)


def save_pvnet_outputs(
    pvnet_model: PVNetBaseModel,
    dataset: SummationDataset,
    save_dir: str,
    max_num_samples: int | None,
    seed: int | None,
    num_workers: int,
    prefetch_factor: int | None,
) -> None:
    """Run PVNet over a random subset of the dataset and save the summation samples.

    Each saved sample replaces the PVNet inputs with the PVNet outputs.

    Args:
        pvnet_model: The PVNet model, which is run on the device its parameters are on
        dataset: The dataset to draw samples from
        save_dir: Existing directory the samples are saved into as numbered .pt files
        max_num_samples: The number of samples to save. None saves the whole dataset.
        seed: Seed for choosing and ordering the samples
        num_workers: Number of workers to use in multiprocess sample loading
        prefetch_factor: Number of samples prefetched by each worker
    """
    device = next(pvnet_model.parameters()).device
    indices = np.random.default_rng(seed).permutation(len(dataset))[:max_num_samples]

    # Samples are already collated across locations, so no further batching is applied
    dataloader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=None,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        multiprocessing_context="forkserver" if num_workers > 0 else None,
    )

    for i, (pvnet_inputs, sum_sample) in enumerate(tqdm(dataloader)):
        x = move_data_to_device(pvnet_inputs, device)
        pvnet_outputs = pvnet_model(x).detach().cpu()
        torch.save({**sum_sample, "pvnet_outputs": pvnet_outputs}, f"{save_dir}/{i:06}.pt")


def train(config: DictConfig) -> None:
    """Contains training pipeline.

    Instantiates all PyTorch Lightning objects from config.

    Args:
        config (DictConfig): Configuration composed by Hydra.
    """

    pvnet_model = PVNetBaseModel.from_pretrained(
        model_id=config.datamodule.pvnet_model.model_id,
        revision=config.datamodule.pvnet_model.revision
    )

    # The PVNet locations are those in the locations CSV saved with the model
    (pvnet_locations_path,) = PVNetBaseModel.get_model_files(
        config.datamodule.pvnet_model.model_id,
        config.datamodule.pvnet_model.revision,
        [LOCATIONS_NAME],
    )
    num_pvnet_locations = len(open_locations(pvnet_locations_path))

    # Set summation model parameters to align with the input PVNet model. These keys may be new,
    # so the config is temporarily opened to new keys
    with open_dict(config):
        config.model.model.output_sequence_length = pvnet_model.output_sequence_length
        config.model.model.num_input_locations = num_pvnet_locations
        config.model.model.input_quantiles = pvnet_model.output_quantiles

    # Set seed for random number generators in pytorch, numpy and python.random
    if "seed" in config:
        seed_everything(config.seed, workers=True)

    # Save the PVNet predictions before training the summation model
    sample_dir = (
        f"{config.sample_save_dir}/{config.datamodule.pvnet_model.model_id}"
        f"/{config.datamodule.pvnet_model.revision}"
    )

    if os.path.isdir(sample_dir):
        logger.info(
            f"PVNet output directory already exists: {sample_dir}\n"
            "Skipping saving new outputs. The existing saved outputs will be loaded."
        )
    else:
        logger.info(f"Saving PVNet outputs to {sample_dir}")

        # Outputs are saved to a temporary directory which is renamed once saving has finished,
        # so the sample directory only exists if it is complete
        partial_dir = f"{sample_dir}.partial"
        if os.path.exists(partial_dir):
            raise FileExistsError(
                f"'{partial_dir}' exists, so a previous run stopped while saving PVNet outputs. "
                "Delete it to save the outputs again."
            )
        os.makedirs(f"{partial_dir}/train")
        os.makedirs(f"{partial_dir}/val")

        # The first device the trainer config would use. Unset keys take the Trainer's defaults
        device = Fabric(
            accelerator=config.trainer.get("accelerator", "auto"),
            devices=config.trainer.get("devices", "auto"),
        ).device

        # Move to device and disable gradients for inference
        pvnet_model.to(device).requires_grad_(False)

        pvnet_data_config = create_pvnet_data_config(
            repo=config.datamodule.pvnet_model.model_id,
            commit=config.datamodule.pvnet_model.revision,
            data_source_paths=OmegaConf.to_container(
                config.datamodule.data_source_paths, resolve=True
            ),
        )

        pvnet_data_config_path = f"{partial_dir}/pvnet_data_config.yaml"
        save_yaml_configuration(pvnet_data_config, pvnet_data_config_path)

        # Only the val dropout and NWP delays are fixed by the seed
        for split, time_periods, dataset_seed, max_num_samples in [
            (
                "train",
                config.datamodule.train_period,
                None,
                config.datamodule.max_num_train_samples,
            ),
            (
                "val",
                config.datamodule.val_period,
                config.datamodule.seed,
                config.datamodule.max_num_val_samples,
            ),
        ]:
            logger.info(f"Saving {split} outputs")

            pvnet_dataset = PVNetConcurrentDataset(
                pvnet_data_config_path, time_periods, seed=dataset_seed
            )

            # Pickling the dataset speeds up instantiation of multiple workers a lot. Only this run
            # writes to the save directory, so the pickle cannot clash with another run's
            pickle_path = f"{partial_dir}/{split}_dataset.pkl"
            pvnet_dataset.presave_pickle(pickle_path)

            try:
                save_pvnet_outputs(
                    pvnet_model=pvnet_model,
                    dataset=SummationDataset(
                        pvnet_dataset=pvnet_dataset,
                        national_location_csv_path=config.datamodule.national_location_csv_path,
                    ),
                    save_dir=f"{partial_dir}/{split}",
                    max_num_samples=max_num_samples,
                    seed=config.datamodule.seed,
                    num_workers=config.datamodule.num_workers,
                    prefetch_factor=config.datamodule.prefetch_factor,
                )
            finally:
                os.remove(pickle_path)

        os.rename(partial_dir, sample_dir)


    datamodule = PresavedDataModule(
        sample_dir=sample_dir,
        batch_size=config.datamodule.batch_size,
        num_workers=config.datamodule.num_workers,
        prefetch_factor=config.datamodule.prefetch_factor,
        persistent_workers=config.datamodule.persistent_workers,
    )

    loggers: list[Logger] = []
    if "logger" in config:
        for lg_conf in config.logger.values():
            loggers.append(hydra.utils.instantiate(lg_conf))

    callbacks: list[Callback] = []
    if "callbacks" in config:
        for cb_conf in config.callbacks.values():
            callbacks.append(hydra.utils.instantiate(cb_conf))

    # Align the wandb id with the checkpoint path
    # - only works if wandb logger and model checkpoint used
    # - this makes it easy to push the model to huggingface
    wandb_logger = next((lg for lg in loggers if isinstance(lg, WandbLogger)), None)

    # Set the output directory based on the wandb-id of the run
    if wandb_logger is not None:
        ckpt_callbacks = [cb for cb in callbacks if isinstance(cb, ModelCheckpoint)]
        if ckpt_callbacks:
            # Calling the .experiment property instantiates a wandb run
            wandb_id = wandb_logger.experiment.id

            # Save the run results to the expected parent folder but with the folder name
            # set by the wandb ID
            ckpt_dir = f"{os.path.dirname(ckpt_callbacks[0].dirpath)}/{wandb_id}"

            # Point every ckpt callback at same folder
            for callback in ckpt_callbacks:
                callback.dirpath = ckpt_dir

            # Save config files to the same folder as the checkpoints
            os.makedirs(ckpt_dir)
            OmegaConf.save(config.model, f"{ckpt_dir}/{MODEL_CONFIG_NAME}")
            OmegaConf.save(config.datamodule, f"{ckpt_dir}/{DATAMODULE_CONFIG_NAME}")

            # Save the national location CSV to the output directory and to wandb
            national_location_save_path = f"{ckpt_dir}/{NATIONAL_LOCATION_NAME}"
            shutil.copyfile(
                config.datamodule.national_location_csv_path, national_location_save_path
            )
            wandb_logger.experiment.save(national_location_save_path, base_path=ckpt_dir)

            # Save the full hydra config to the output directory and to wandb
            OmegaConf.save(config, f"{ckpt_dir}/{FULL_CONFIG_NAME}")
            wandb_logger.experiment.save(f"{ckpt_dir}/{FULL_CONFIG_NAME}", base_path=ckpt_dir)

    model = hydra.utils.instantiate(config.model)
                
    trainer: Trainer = hydra.utils.instantiate(
        config.trainer,
        logger=loggers,
        callbacks=callbacks,
        _convert_="partial",
    )

    trainer.fit(model=model, datamodule=datamodule)
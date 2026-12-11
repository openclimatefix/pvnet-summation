"""Utilities for training"""
import logging

import rich.syntax
import rich.tree
from lightning.pytorch.utilities import rank_zero_only
from ocf_data_sampler.config import PVNetDataConfig, load_yaml_configuration
from omegaconf import DictConfig, OmegaConf
from pvnet.models.base_model import BaseModel as PVNetBaseModel
from pvnet.utils import DATA_CONFIG_NAME, LOCATIONS_NAME

logger = logging.getLogger(__name__)


def maybe_apply_debug_mode(config: DictConfig) -> None:
    """Check if debugging run is requested and force debug-frendly configuration

    Controlled by main config file

    Modifies DictConfig in place.

    Args:
        config (DictConfig): Configuration composed by Hydra.
    """

    # Force debugger friendly configuration if <config.trainer.fast_dev_run=True>
    if config.trainer.get("fast_dev_run"):
        logger.info("Forcing debugger friendly configuration! <config.trainer.fast_dev_run=True>")
        # Debuggers don't like GPUs or multiprocessing. Each key is only overwritten if it already
        # exists, so the config does not need to be opened to new keys
        if config.trainer.get("gpus"):
            config.trainer.gpus = 0
        if config.datamodule.get("pin_memory"):
            config.datamodule.pin_memory = False
        if config.datamodule.get("num_workers"):
            config.datamodule.num_workers = 0
        if config.datamodule.get("persistent_workers"):
            config.datamodule.persistent_workers = False
        if config.datamodule.get("prefetch_factor"):
            config.datamodule.prefetch_factor = None


@rank_zero_only
def print_config(
    config: DictConfig,
    fields: tuple[str, ...] = (
        "trainer",
        "model",
        "datamodule",
        "callbacks",
        "logger",
        "seed",
    ),
    resolve: bool = True,
) -> None:
    """Prints content of DictConfig using Rich library and its tree structure.

    Args:
        config (DictConfig): Configuration composed by Hydra.
        fields (tuple[str, ...], optional): Determines which main fields from config will
        be printed and in what order.
        resolve (bool, optional): Whether to resolve reference fields of DictConfig.
    """

    style = "dim"
    tree = rich.tree.Tree("CONFIG", style=style, guide_style=style)

    for field in fields:
        branch = tree.add(field, style=style, guide_style=style)

        config_section = config.get(field)
        branch_content = str(config_section)
        if isinstance(config_section, DictConfig):
            branch_content = OmegaConf.to_yaml(config_section, resolve=resolve)

        branch.add(rich.syntax.Syntax(branch_content, "yaml"))

    rich.print(tree)

def populate_config_with_data_data_filepaths(
    config: PVNetDataConfig,
    data_source_paths: dict,
) -> PVNetDataConfig:
    """Populate the data source filepaths in the config in place

    Args:
        config: The data config
        data_source_paths: A dictionary of data paths for the different input sources. NWP paths
            are keyed by provider.
    """

    config.generation.zarr_path = data_source_paths["generation"]

    if config.satellite is not None:
        config.satellite.zarr_path = data_source_paths["satellite"]

    if config.nwp is not None:
        for nwp_source, nwp_config in config.nwp.items():
            if nwp_config.provider not in data_source_paths["nwp"]:
                raise ValueError(
                    f"Missing NWP path for provider '{nwp_config.provider}' used by NWP source "
                    f"'{nwp_source}'"
                )
            nwp_config.zarr_path = data_source_paths["nwp"][nwp_config.provider]

    return config


def create_pvnet_data_config(
    repo: str,
    commit: str,
    data_source_paths: dict,
) -> PVNetDataConfig:
    """Create the data config needed to run the PVNet model

    The locations CSV saved with the PVNet model is used, so the locations match those the model
    was trained on.
    """
    data_config_path, locations_path = PVNetBaseModel.get_model_files(
        repo, commit, [DATA_CONFIG_NAME, LOCATIONS_NAME]
    )

    data_config = load_yaml_configuration(data_config_path)
    data_config = populate_config_with_data_data_filepaths(data_config, data_source_paths)
    data_config.sampling_grid.locations_csv_path = locations_path

    return data_config

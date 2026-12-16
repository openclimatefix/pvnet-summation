"""Load a model from its checkpoint directory"""

import glob

import hydra
import torch
import yaml

from pvnet_summation.utils import (
    DATAMODULE_CONFIG_NAME,
    FULL_CONFIG_NAME,
    MODEL_CONFIG_NAME,
    NATIONAL_LOCATION_NAME,
)


def get_model_from_checkpoints(
    checkpoint_dir_path: str,
    val_best: bool = True,
) -> tuple[torch.nn.Module, dict, str, str, str]:
    """Load a model from its checkpoint directory

    Args:
        checkpoint_dir_path: str path to the directory with the model files
        val_best (optional): if True, load the best epoch model; otherwise, load the last

    Returns:
        tuple:
            model: nn.Module of pretrained model.
            model_config: dict of model config used to train the model.
            datamodule_config: path to datamodule used to create samples e.g train/test split info.
            national_location_path: path to the locations CSV containing only the national
                location.
            experiment_configs: path to the full experimental config.

    """

    # Load lightning training module
    with open(f"{checkpoint_dir_path}/{MODEL_CONFIG_NAME}") as cfg:
        model_config = yaml.load(cfg, Loader=yaml.FullLoader)

    lightning_module = hydra.utils.instantiate(model_config)

    if val_best:
        # Only one epoch (best) saved per model
        files = glob.glob(f"{checkpoint_dir_path}/epoch*.ckpt")
        if len(files) != 1:
            raise ValueError(
                f"Found {len(files)} checkpoints @ {checkpoint_dir_path}/epoch*.ckpt. Expected one."
            )
        
        checkpoint = torch.load(files[0], map_location="cpu", weights_only=True)
    else:
        checkpoint = torch.load(
            f"{checkpoint_dir_path}/last.ckpt", 
            map_location="cpu", 
            weights_only=True,
        )

    lightning_module.load_state_dict(state_dict=checkpoint["state_dict"])

    # Extract the model from the lightning module
    model = lightning_module.model
    model_config = model_config["model"]

    # These files are saved alongside the checkpoints during training
    datamodule_config = f"{checkpoint_dir_path}/{DATAMODULE_CONFIG_NAME}"
    national_location_path = f"{checkpoint_dir_path}/{NATIONAL_LOCATION_NAME}"
    experiment_config = f"{checkpoint_dir_path}/{FULL_CONFIG_NAME}"

    return model, model_config, datamodule_config, national_location_path, experiment_config

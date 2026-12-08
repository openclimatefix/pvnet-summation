"""Base model for all PVNet submodels"""
import logging
import os
import shutil
import time
from importlib.metadata import version
from math import prod
from pathlib import Path

import hydra
import torch
import yaml
from huggingface_hub import ModelCard, ModelCardData, snapshot_download
from huggingface_hub.hf_api import HfApi
from safetensors.torch import load_file, save_file

from pvnet_summation.types import SumTensorBatch
from pvnet_summation.utils import (
    DATAMODULE_CONFIG_NAME,
    FULL_CONFIG_NAME,
    MODEL_CARD_NAME,
    MODEL_CONFIG_NAME,
    NATIONAL_LOCATION_NAME,
    PYTORCH_WEIGHTS_NAME,
)

logger = logging.getLogger(__name__)


def santize_datamodule(config: dict) -> dict:
    """Create new datamodule config which only keeps the details required for inference"""
    return {"pvnet_model": config["pvnet_model"]}

def download_from_hf(
    repo_id: str,
    filename: str | list[str],
    revision: str,
    cache_dir: str | None,
    force_download: bool,
    max_retries: int = 5,
    wait_time: int = 10,
    token: bool | str | None = None,
) -> str | list[str]:
    """Tries to download one or more files from HuggingFace up to max_retries times.

    Args:
        repo_id: HuggingFace repo ID
        filename: Name of the file(s) to download
        revision: Specific model revision
        cache_dir: Cache directory
        force_download: Whether to force a new download
        max_retries: Maximum number of retry attempts
        wait_time: Wait time (in seconds) before retrying
        token:
            HF authentication token. If True, the token is read from the HuggingFace config folder.
            If a string, it is used as the authentication token.

    Returns:
        The local file path of the downloaded file(s)
    """
    for attempt in range(1, max_retries + 1):
        try:
            save_dir = snapshot_download(
                repo_id=repo_id,
                allow_patterns=filename,
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                token=token,
            )

            if isinstance(filename, list):
                return [f"{save_dir}/{f}" for f in filename]
            else:
                return f"{save_dir}/{filename}"
        
        except Exception as e:
            if attempt == max_retries:
                raise Exception(
                    f"Failed to download {filename} from {repo_id} after {max_retries} attempts."
                ) from e
            logger.warning(
                
                    f"Attempt {attempt}/{max_retries} failed to download {filename} "
                    f"from {repo_id}. Retrying in {wait_time} seconds..."
                
            )
            time.sleep(wait_time)


class HuggingfaceMixin:
    """Mixin for saving and loading model to and from huggingface"""

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        revision: str,
        cache_dir: str | None = None,
        force_download: bool = False,
        strict: bool = True,
        token: bool | str | None = None,
    ) -> "BaseModel":
        """Load Pytorch pretrained weights and return the loaded model."""

        model_file, config_file = cls.get_model_files(
            model_id,
            revision,
            [PYTORCH_WEIGHTS_NAME, MODEL_CONFIG_NAME],
            cache_dir=cache_dir,
            force_download=force_download,
            token=token,
        )

        with open(config_file, "r") as f:
            model = hydra.utils.instantiate(yaml.safe_load(f))

        state_dict = load_file(model_file)
        model.load_state_dict(state_dict, strict=strict)  # type: ignore
        model.eval()  # type: ignore

        return model
    
    @classmethod
    def get_model_files(
        cls,
        model_id: str,
        revision: str,
        filenames: list[str],
        cache_dir: str | None = None,
        force_download: bool = False,
        token: bool | str | None = None,
    ) -> list[str]:
        """Get local paths to files saved with a model, downloading them if needed.

        Args:
            model_id: A local model directory, or a HuggingFace repo ID.
            revision: The HuggingFace revision. Unused for a local directory.
            filenames: Names of the files to get, such as `DATAMODULE_CONFIG_NAME` or
                `NATIONAL_LOCATION_NAME`.
            cache_dir: HuggingFace cache directory.
            force_download: Whether to force a new download.
            token: HuggingFace authentication token. See `download_from_hf`.

        Returns:
            The local paths of the files, in the same order as `filenames`.
        """
        if os.path.isdir(model_id):
            return [os.path.join(model_id, filename) for filename in filenames]

        return download_from_hf(
            repo_id=model_id,
            filename=filenames,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            max_retries=5,
            wait_time=10,
            token=token,
        )

    def _save_model_weights(self, save_directory: str) -> None:
        """Save weights from a Pytorch model to a local directory."""
        save_file(self.state_dict(), f"{save_directory}/{PYTORCH_WEIGHTS_NAME}")

    def save_pretrained(
        self,
        save_directory: str,
        model_config: dict,
        wandb_repo: str,
        wandb_id: str,
        card_template_path: str,
        datamodule_config_path: str,
        national_location_path: str,
        experiment_config_path: str | None = None,
        hf_repo_id: str | None = None,
        push_to_hub: bool = False,
    ) -> None:
        """Save weights in local directory or upload to huggingface hub.

        Args:
            save_directory:
                Path to directory in which the model weights and configuration will be saved.
            model_config (`dict`):
                Model configuration specified as a key/value dictionary.
            wandb_repo: Identifier of the repo on wandb.
            wandb_id: Identifier of the model on wandb.
            datamodule_config_path:
                The path to the datamodule config.
            national_location_path: The path to the locations CSV containing only the national
                location.
            card_template_path: Path to the HuggingFace model card template. Defaults to card in
                PVNet library if set to None.
            experiment_config_path:
                The path to the full experimental config.
            hf_repo_id:
                ID of your repository on the Hub. Used only if `push_to_hub=True`. Will default to
                the folder name if not provided.
            push_to_hub (`bool`, *optional*, defaults to `False`):
                Whether or not to push your model to the HuggingFace Hub after saving it.
        """

        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        # Save model weights/files
        self._save_model_weights(save_directory)

        # Save the model config
        if isinstance(model_config, dict):
            with open(save_directory / MODEL_CONFIG_NAME, "w") as outfile:
                yaml.dump(model_config, outfile, sort_keys=False, default_flow_style=False)

        # Sanitize and save the datamodule config
        with open(datamodule_config_path) as cfg:
            datamodule_config = yaml.load(cfg, Loader=yaml.FullLoader)

        datamodule_config = santize_datamodule(datamodule_config)

        with open(save_directory / DATAMODULE_CONFIG_NAME, "w") as outfile:
            yaml.dump(datamodule_config, outfile, sort_keys=False, default_flow_style=False)

        shutil.copyfile(national_location_path, save_directory / NATIONAL_LOCATION_NAME)

        # Save the full experimental config
        if experiment_config_path is not None:
            shutil.copyfile(experiment_config_path, save_directory / FULL_CONFIG_NAME)

        card = self.create_hugging_face_model_card(card_template_path, wandb_repo, wandb_id)

        (save_directory / MODEL_CARD_NAME).write_text(str(card))

        if push_to_hub:
            api = HfApi()

            api.upload_folder(
                repo_id=hf_repo_id,
                folder_path=save_directory,
                repo_type="model",
                commit_message=f"Upload model - {wandb_id}",
            )

            # Print the most recent commit hash
            c = api.list_repo_commits(repo_id=hf_repo_id, repo_type="model")[0]

            message = (
                f"The latest commit is now: \n"
                f"    date: {c.created_at} \n"
                f"    commit hash: {c.commit_id}\n"
                f"    by: {c.authors}\n"
                f"    title: {c.title}\n"
            )

            print(message)

    @staticmethod
    def create_hugging_face_model_card(
        card_template_path: str,
        wandb_repo: str,
        wandb_id: str,
    ) -> ModelCard:
        """
        Creates Hugging Face model card

        Args:
            card_template_path: Path to the HuggingFace model card template
            wandb_repo: Identifier of the repo on wandb.
            wandb_id: Identifier of the model on wandb.

        Returns:
            card: ModelCard - Hugging Face model card object
        """

        # Creating and saving model card.
        card_data = ModelCardData(language="en", license="mit", library_name="pytorch")

        link = f"https://wandb.ai/{wandb_repo}/runs/{wandb_id}"
        wandb_link = f" - [{link}]({link})\n"

        # Find package versions for OCF packages
        packages_to_display = ["pvnet-summation", "ocf-data-sampler"]
        packages_and_versions = {package: version(package) for package in packages_to_display}


        package_versions_markdown = ""
        for package, v in packages_and_versions.items():
            package_versions_markdown += f" - {package}=={v}\n"

        return ModelCard.from_template(
            card_data,
            template_path=card_template_path,
            wandb_link=wandb_link,
            package_versions=package_versions_markdown,
        )


class BaseModel(torch.nn.Module, HuggingfaceMixin):
    """Abstract base class for pvnet-summation submodels"""

    def __init__(
        self,
        num_input_locations: int,
        input_quantiles: list[float],
        output_sequence_length: int,
        output_quantiles: list[float],
    ):
        """Abstract base class for pvnet-summation submodels.

        Args:
            num_input_locations: The number of PVNet locations, which must match the PVNet
                locations CSV.
            input_quantiles: The quantiles which PVNet predicts. Must include 0.5, which is used
                for the sum of the locations.
            output_sequence_length: Number of time steps in the forecast, matching the PVNet
                generation target.
            output_quantiles: A list of float (0.0, 1.0) quantiles to predict values for, in
                ascending order. Must include 0.5, which is used as the point prediction. Use [0.5]
                to train on MAE.
        """
        super().__init__()

        if output_quantiles != sorted(output_quantiles):
            raise ValueError("output_quantiles should be in ascending order")
        if 0.5 not in output_quantiles:
            raise ValueError("Quantiles must include 0.5")

        self.output_quantiles = output_quantiles

        self.num_input_locations = num_input_locations
        self.input_quantiles = input_quantiles

        self.output_sequence_length = output_sequence_length

        # Also store the final output shape
        self.output_shape = (self.output_sequence_length, len(output_quantiles))

        # Store the number of output features and that the model should predict for
        self.num_output_features = prod(self.output_shape)

        # Store the expected input shape
        self.input_shape = (
            self.num_input_locations, self.output_sequence_length, len(input_quantiles)
        )

    def _quantiles_to_prediction(self, y_quantiles: torch.Tensor) -> torch.Tensor:
        """Convert network prediction into a point prediction.

        Args:
            y_quantiles: Quantile prediction of network

        Returns:
            torch.Tensor: Point prediction
        """
        # y_quantiles Shape: [batch_size, seq_length, num_quantiles]
        idx = self.output_quantiles.index(0.5)
        return y_quantiles[..., idx]

    def sum_of_locations(self, x: SumTensorBatch) -> torch.Tensor:
        """Compute the sum of the location-level predictions"""
        # Use the median PVNet prediction
        idx = self.input_quantiles.index(0.5)
        y_hat = x["pvnet_outputs"][..., idx]

        return (y_hat * x["relative_capacity"]).sum(dim=1)

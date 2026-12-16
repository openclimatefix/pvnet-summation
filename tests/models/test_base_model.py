"""Test the methods which stem from the BaseModel class"""
import yaml

import pvnet_summation.model_cards
from pvnet_summation.models import BaseModel

card_path = f"{pvnet_summation.model_cards.__path__[0]}/empty_model_card_template.md"


def test_save_load_model(tmp_path, model, raw_model_kwargs, national_location_csv_path):
    """Test loading and saving the model"""

    # Construct the model config
    model_config = {
        "_target_": "pvnet_summation.models.DenseModel",
        **raw_model_kwargs,
    }

    # Create a datamodule
    datamodule_config_path = f"{tmp_path}/datamodule.yaml"
    with open(datamodule_config_path, "w") as f:
        datamodule = {"pvnet_model": {"model_id": "test", "revision": "abc"}}
        yaml.dump(datamodule, f, sort_keys=False, default_flow_style=False)

    # Create an experiment config
    experiment_config_path = f"{tmp_path}/experiment.yaml"
    with open(experiment_config_path, "w") as f:
        yaml.dump({"model": model_config}, f, sort_keys=False, default_flow_style=False)

    # Save the model
    model_output_dir = f"{tmp_path}/saved_model"
    model.save_pretrained(
        save_directory=model_output_dir,
        model_config=model_config,
        wandb_repo="test",
        wandb_id="abc",
        datamodule_config_path=datamodule_config_path,
        national_location_path=national_location_csv_path,
        experiment_config_path=experiment_config_path,
        card_template_path=card_path,
        push_to_hub=False,
    )

    # Load the model
    _ = BaseModel.from_pretrained(model_id=model_output_dir, revision=None)

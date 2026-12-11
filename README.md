# pvnet-summation
[![ease of contribution: hard](https://img.shields.io/badge/ease%20of%20contribution:%20hard-bb2629)](https://github.com/openclimatefix/ocf-meta-repo?tab=readme-ov-file#overview-of-ocfs-nowcasting-repositories)

This project is used for training a model to sum the regional predictions of [PVNet](https://github.com/openclimatefix/pvnet) into a national estimate.

Using the summation model to sum the regional predictions rather than doing a simple sum increases the accuracy of the national predictions and can be configured to produce estimates of the uncertainty range of the national estimate. See the [PVNet](https://github.com/openclimatefix/pvnet) repo for more details and our paper.


## Installation

pvnet-summation requires Python 3.12 or later. We use [uv](https://docs.astral.sh/uv/) to manage
the environment:

```bash
git clone https://github.com/openclimatefix/pvnet-summation
cd pvnet-summation
uv sync
```

`uv sync` creates a `.venv` with pvnet-summation installed in editable mode, along with the training
and development dependencies. Run commands inside it with `uv run`, e.g. `uv run python run.py`, or
activate it with `source .venv/bin/activate`.

To only run inference with a trained model, `uv sync --no-dev` installs the core dependencies,
without the training and development dependencies.

## Getting started with running pvnet-summation

In order to run pvnet-summation, we assume that you are already set up with
[PVNet](https://github.com/openclimatefix/pvnet) and have a trained PVNet model already available either locally or pushed to HuggingFace.

Before running any code, copy the example configuration to a configs directory:

```
cp -r configs.example configs
```

You will be making local amendments to these configs.

### Datasets

The datasets required are the same as documented in
[PVNet](https://github.com/openclimatefix/pvnet). The PVNet locations are taken from the locations
CSV saved with the PVNet model. In addition you will need:

- Generation data for the national total, in the same generation zarr as the PVNet locations. Its
  location ID must not be one of the PVNet locations.
- A locations CSV containing only the national location. It has the same format as the PVNet
  locations CSV, and its coordinates are used to calculate the solar position.

The national generation and capacity are assumed to be available, and the capacity non-zero, at
every time used for training.


### Training pvnet-summation

How pvnet-summation is run is determined by the extensive configuration in the config files. The
configs stored in `configs.example`.

Make sure to update the following config files before training your model:


1. At the very start of training we loop over all of the input samples and make predictions for them using PVNet. These predictions are saved to disk and will be loaded in the training loop for more efficient training. In `configs/config.yaml` update `sample_save_dir` to set where the predictions will be saved to.

2. In `configs/datamodule/default.yaml`:
  - Update `pvnet_model.model_id` and `pvnet_model.revision` to point to the Huggingface commit or local directory where the exported PVNet model is.
  - Update `data_source_paths` to point to the input data. NWP paths are listed by provider, e.g. `mo_ukv` or `ecmwf_ifs`. These are filled into the data configuration saved with the PVNet model.
  - Set `national_location_csv_path` to the locations CSV containing only the national location.
  - Set `train_period` and `val_period` to control the time ranges of the train and val period
  - Optionally set `max_num_train_samples` and `max_num_val_samples` to limit the number of possible train and validation example which will be used.

3. In `configs/model/default.yaml`:
    - Update the hyperparameters and structure of the summation model
4. In `configs/trainer/default.yaml`:
    - Set `accelerator: cpu` if running on a system without a supported GPU


Assuming you have updated the configs, you should now be able to run:

```
uv run python run.py
```


## Testing

You can use `uv run pytest tests` to run tests

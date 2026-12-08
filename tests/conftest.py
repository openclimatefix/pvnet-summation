import os

import hydra
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
import yaml
from lightning.pytorch.utilities import move_data_to_device
from ocf_data_sampler.config import load_yaml_configuration, save_yaml_configuration
from torch.utils.data import default_collate

from pvnet_summation.data.datamodule import PresavedDataset, StreamedDataModule
from pvnet_summation.models import DenseModel
from pvnet_summation.types import SumTensorBatch

_top_test_directory = os.path.dirname(os.path.realpath(__file__))


uk_sat_area = {
    "msg_seviri_rss_3km": {
        "projection": {
            "proj": "geos",
            "lon_0": 9.5,
            "h": 35785831,
            "x_0": 0,
            "y_0": 0,
            "a": 6378169,
            "rf": 295.488065897014,
            "no_defs": None,
            "type": "crs",
        },
    },
}

# The national location is in the generation data, but is not one of the PVNet locations
NATIONAL_LOCATION_ID = "location_0"
PVNET_LOCATION_IDS = [f"location_{i}" for i in range(1, 318)]


@pytest.fixture(scope="session")
def session_tmp_path(tmp_path_factory):
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="session")
def sat_zarr_path(session_tmp_path) -> str:
    variables = [
        "IR_016", "IR_039", "IR_087", "IR_097", "IR_108", "IR_120",
        "IR_134", "VIS006", "VIS008", "WV_062", "WV_073",
    ]
    times = pd.date_range("2023-01-01 00:00", "2023-01-01 12:00", freq="5min")
    y = np.linspace(start=4191563, stop=5304712, num=100)
    x = np.linspace(start=15002, stop=-1824245, num=100)

    coords = {
        "channel": variables,
        "time_utc": times,
        "y_geostationary": y,
        "x_geostationary": x,
    }

    data = np.zeros(shape=[len(v) for v in coords.values()], dtype=np.float32)

    ds = xr.Dataset(
        data_vars={"data": (tuple(coords), data)},
        coords=coords,
        attrs={"area": uk_sat_area},
    )

    zarr_path = session_tmp_path / "test_sat.zarr"
    ds.to_zarr(zarr_path, encoding={"data": {"chunks": (len(variables), 10, len(y), len(x))}})

    return zarr_path


@pytest.fixture(scope="session")
def ukv_zarr_path(session_tmp_path) -> str:
    init_times = pd.date_range(start="2023-01-01 00:00", freq="180min", periods=2)
    variables = ["si10", "dswrf", "t", "prate"]
    steps = pd.timedelta_range("0h", "14h", freq="1h")
    x = np.linspace(-239_000, 857_000, 200)
    y = np.linspace(-183_000, 1425_000, 200)

    coords = {
        "init_time_utc": init_times,
        "variable": variables,
        "step": steps,
        "x_osgb": x,
        "y_osgb": y,
    }

    data = np.random.uniform(
        low=0,
        high=200,
        size=[len(v) for v in coords.values()],
    ).astype(np.float32)

    ds = xr.Dataset(data_vars={"UKV": (tuple(coords), data)}, coords=coords)

    zarr_path = session_tmp_path / "ukv_nwp.zarr"
    ds.to_zarr(zarr_path, encoding={"UKV": {"chunks": (1, len(variables), len(steps), 50, 50)}})
    return zarr_path


@pytest.fixture(scope="session")
def ecmwf_zarr_path(session_tmp_path) -> str:
    init_times = pd.date_range(start="2023-01-01 00:00", freq="6h", periods=2)
    variables = ["t2m", "dswrf", "mcc"]
    steps = pd.timedelta_range("0h", "14h", freq="1h")
    lons = np.arange(-12.0, 3.0, 0.1)
    lats = np.arange(48.0, 65.0, 0.1)

    coords = {
        "init_time_utc": init_times,
        "variable": variables,
        "step": steps,
        "longitude": lons,
        "latitude": lats,
    }

    data = np.random.uniform(
        low=0,
        high=200,
        size=[len(v) for v in coords.values()],
    ).astype(np.float32)

    ds = xr.Dataset(data_vars={"ECMWF_UK": (tuple(coords), data)}, coords=coords)

    zarr_path = session_tmp_path / "ukv_ecmwf.zarr"
    ds.to_zarr(
        zarr_path, encoding={"ECMWF_UK": {"chunks": (1, len(variables), len(steps), 50, 50)}}
    )
    return zarr_path


@pytest.fixture(scope="session")
def locations_csv_path(session_tmp_path) -> str:
    # Rough UK bounding box
    lat_min, lat_max = 49.9, 58.7
    lon_min, lon_max = -8.6, 1.8

    # Generate random uniform points
    df_locations = pd.DataFrame(
        {
            "location_id": PVNET_LOCATION_IDS,
            "longitude": np.random.uniform(lon_min, lon_max, len(PVNET_LOCATION_IDS)),
            "latitude": np.random.uniform(lat_min, lat_max, len(PVNET_LOCATION_IDS)),
        }
    )

    csv_path = session_tmp_path / "locations.csv"
    df_locations.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture(scope="session")
def national_location_csv_path(session_tmp_path) -> str:
    # The UK national centroid
    df_national = pd.DataFrame(
        {
            "location_id": [NATIONAL_LOCATION_ID],
            "longitude": [-2.618847881903495],
            "latitude": [54.02258738894808],
        }
    )

    csv_path = session_tmp_path / "national_location.csv"
    df_national.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture(scope="session")
def generation_zarr_path(session_tmp_path) -> str:
    times = pd.date_range("2023-01-01 00:00", "2023-01-02 00:00", freq="30min")
    location_ids = [NATIONAL_LOCATION_ID, *PVNET_LOCATION_IDS]

    capacity = np.ones((len(times), len(location_ids)))
    generation = np.random.uniform(0, 200, (len(times), len(location_ids))).astype(np.float32)

    ds_uk = xr.Dataset(
        data_vars={
            "capacity_mwp": (("time_utc", "location_id"), capacity),
            "generation_mw": (("time_utc", "location_id"), generation),
        },
        coords={
            "time_utc": times,
            "location_id": location_ids,
        },
    )

    zarr_path = session_tmp_path / "uk_generation.zarr"
    ds_uk.to_zarr(zarr_path)
    return zarr_path


@pytest.fixture(scope="session")
def data_config_path(
    session_tmp_path,
    sat_zarr_path,
    ukv_zarr_path,
    ecmwf_zarr_path,
    generation_zarr_path,
    locations_csv_path,
) -> str:

    # Populate the config with the generated data paths
    config = load_yaml_configuration(f"{_top_test_directory}/test_data/data_config.yaml")
    config.nwp["ukv"].zarr_path = str(ukv_zarr_path)
    config.nwp["ecmwf"].zarr_path = str(ecmwf_zarr_path)
    config.satellite.zarr_path = str(sat_zarr_path)
    config.generation.zarr_path = str(generation_zarr_path)
    config.sampling_grid.locations_csv_path = str(locations_csv_path)

    filename = f"{session_tmp_path}/data_config.yaml"
    save_yaml_configuration(config, filename)
    return filename


@pytest.fixture(scope="session")
def pvnet_model_config() -> dict:
    model_config_path = f"{_top_test_directory}/test_data/pvnet_model_config.yaml"
    with open(model_config_path, "r") as stream:
        model_config = yaml.safe_load(stream)
    return model_config


@pytest.fixture(scope="session")
def presaved_samples_dir(
    session_tmp_path, data_config_path, national_location_csv_path, pvnet_model_config
) -> str:
        
    num_samples = 20
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create a PVNet model
    pvnet_model = hydra.utils.instantiate(pvnet_model_config)
    pvnet_model.to(device).requires_grad_(False)

    # Save PVNet predictions
    sample_dir = f"{session_tmp_path}/samples"
    os.makedirs(f"{sample_dir}/train")
    os.makedirs(f"{sample_dir}/val")

    datamodule = StreamedDataModule(
        configuration=data_config_path,
        national_location_csv_path=national_location_csv_path,
        num_workers=0,
        prefetch_factor=None,
        persistent_workers=False,
    )

    datamodule.setup()

    dataloader = datamodule.train_dataloader(shuffle=True)

    sample = next(iter(dataloader))

    del dataloader

    # Run PVNet inputs though model
    x = move_data_to_device(sample["pvnet_inputs"], device)
    pvnet_outputs = pvnet_model(x).detach().cpu()

    # Create version of sample without the PVNet inputs and save
    sample_to_save = {k: v.clone() for k, v in sample.items() if k!="pvnet_inputs"}

    sample_to_save["pvnet_outputs"] = pvnet_outputs

    for i in range(num_samples):
        torch.save(sample_to_save, f"{sample_dir}/train/{i:06}.pt")
        torch.save(sample_to_save, f"{sample_dir}/val/{i:06}.pt")
        
    return sample_dir


@pytest.fixture()
def raw_model_kwargs(pvnet_model_config) -> dict:
    return dict(
        output_network = dict(
            _target_ = "pvnet.models.late_fusion.output_networks.ResidualLinearNetwork",
            _partial_ = True,
            fc_hidden_features = 128,
            n_res_blocks = 2,
            n_res_block_layers = 2,
            dropout_frac = 0.0,
        ),
        predict_difference_from_sum=True,
        output_sequence_length = pvnet_model_config["output_sequence_length"],
        num_input_locations = len(PVNET_LOCATION_IDS),
        input_quantiles = pvnet_model_config["output_quantiles"],
        output_quantiles = [0.1, 0.5, 0.9],
    )


@pytest.fixture()
def model_kwargs(raw_model_kwargs) -> dict:
    return hydra.utils.instantiate(raw_model_kwargs)


@pytest.fixture()
def model(model_kwargs) -> DenseModel:
    return DenseModel(**model_kwargs)


@pytest.fixture(scope="session")
def batch(presaved_samples_dir) -> SumTensorBatch:
    dataset = PresavedDataset(sample_dir=f"{presaved_samples_dir}/train")
    sample = dataset[0]
    return default_collate([sample, sample])

import numpy as np
import xarray as xr
from ocf_data_sampler.datasets import PVNetConcurrentDataset

from pvnet_summation.data.datamodule import PresavedDataset, SummationDataset


def test_summationdataset(data_config_path, national_location_csv_path, generation_zarr_path):
    dataset = SummationDataset(
        pvnet_dataset=PVNetConcurrentDataset(data_config_path),
        national_location_csv_path=national_location_csv_path,
    )
    pvnet_inputs, sample = dataset[0]

    expected_keys = {"target", "valid_times", "relative_capacity", "azimuth", "elevation"}
    assert set(sample.keys())==expected_keys

    # The data config's target window is 30 to 480 minutes after t0 in 30 minute steps
    t0 = dataset.pvnet_dataset.sample_index[0]
    expected_valid_times = t0 + np.arange(30, 481, 30).astype("timedelta64[m]")

    np.testing.assert_array_equal(
        sample["valid_times"], expected_valid_times.astype("datetime64[s]").astype(np.int64)
    )

    # There are 317 PVNet locations and 16 target times
    assert sample["relative_capacity"].shape == (317, 16)

    ds_gen = xr.open_zarr(generation_zarr_path).sel(time_utc=expected_valid_times)
    ds_national = ds_gen.sel(location_id="location_0")
    ds_locations = ds_gen.sel(location_id=pvnet_inputs["location_id"])

    # Each PVNet location's capacity relative to the national capacity at the same time
    expected_relative_capacity = ds_locations["capacity_mwp"] / ds_national["capacity_mwp"]
    np.testing.assert_allclose(
        sample["relative_capacity"],
        expected_relative_capacity.transpose("location_id", "time_utc").values,
        rtol=1e-6,
    )

    expected_target = ds_national["generation_mw"] / ds_national["capacity_mwp"]
    np.testing.assert_allclose(sample["target"], expected_target.values, rtol=1e-6)


def test_presaveddataset(presaved_samples_dir):
    dataset = PresavedDataset(sample_dir=f"{presaved_samples_dir}/train")
    sample = dataset[0]

    expected_keys = {
        "pvnet_outputs", "target", "valid_times", "relative_capacity", "azimuth", "elevation",
    }
    assert set(sample.keys())==expected_keys

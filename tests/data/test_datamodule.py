import numpy as np
import xarray as xr

from pvnet_summation.data.datamodule import PresavedDataset, StreamedDataset


def test_streameddataset(data_config_path, national_location_csv_path, generation_zarr_path):
    dataset = StreamedDataset(data_config_path, national_location_csv_path)
    sample = dataset[0]

    expected_keys = set(
        [
            "pvnet_inputs", "target", "valid_times", "relative_capacity",
            "azimuth", "elevation",
        ]
    )
    assert set(sample.keys())==expected_keys

    # The data config's target window is 30 to 480 minutes after t0 in 30 minute steps
    valid_times = dataset.sample_index[0] + np.arange(30, 481, 30).astype("timedelta64[m]")

    # There are 317 PVNet locations
    assert sample["relative_capacity"].shape == (317, 16)

    # The national capacity is 1 MW, so the target is the national generation
    national_generation = xr.open_zarr(generation_zarr_path)["generation_mw"].sel(
        location_id="location_0", time_utc=valid_times
    )
    np.testing.assert_allclose(sample["target"], national_generation.values)


def test_presaveddataset(presaved_samples_dir):
    dataset = PresavedDataset(sample_dir=f"{presaved_samples_dir}/train")
    sample = dataset[0]

    expected_keys = set(
        [
            "pvnet_outputs", "target", "valid_times", "relative_capacity",
            "azimuth", "elevation",
        ]
    )
    assert set(sample.keys())==expected_keys

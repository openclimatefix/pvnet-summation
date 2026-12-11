"""Build the summation model inputs for one sample."""

import numpy as np
from numpy.typing import NDArray
from ocf_data_sampler.common.time_utils import get_posix_timestamp
from ocf_data_sampler.transforms import calculate_azimuth_and_elevation

from pvnet_summation.types import SumNumpySample


def build_sum_inputs(
    valid_times: NDArray[np.datetime64],
    location_capacities_mwp: NDArray[np.float32],
    national_capacity_mwp: NDArray[np.float32],
    longitude: float,
    latitude: float,
) -> SumNumpySample:
    """Build the summation model inputs which accompany the PVNet outputs.

    Args:
        valid_times: (time,) valid-times of the forecast
        location_capacities_mwp: (location, time) capacities of the PVNet locations in MW
        national_capacity_mwp: (time,) national capacity in MW
        longitude: The longitude of the national centroid
        latitude: The latitude of the national centroid
    """

    azimuth, elevation = calculate_azimuth_and_elevation(valid_times, longitude, latitude)

    return {
        "valid_times": get_posix_timestamp(valid_times),
        "relative_capacity": location_capacities_mwp / national_capacity_mwp,
        "azimuth": azimuth.astype(np.float32) / 360,
        "elevation": elevation.astype(np.float32) / 180 + 0.5,
    }

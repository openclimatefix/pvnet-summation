import numpy as np

from pvnet_summation.data.sample import build_sum_inputs


def test_build_sum_inputs():
    valid_times = np.array(
        ["2024-06-01T00:00", "2024-06-01T00:30", "2024-06-01T01:00"], dtype="datetime64[s]"
    )
    location_capacities = np.array([[1, 1, 3], [1, 3, 3]], dtype=np.float32)
    national_capacity = np.array([2, 4, 6], dtype=np.float32)

    sum_inputs = build_sum_inputs(
        valid_times=valid_times,
        location_capacities_mwp=location_capacities,
        national_capacity_mwp=national_capacity,
        longitude=-1.0,
        latitude=53.0,
    )

    # 2024-06-01T00:00 is 1717200000 seconds after the Unix epoch
    np.testing.assert_array_equal(
        sum_inputs["valid_times"], [1717200000, 1717201800, 1717203600]
    )
    np.testing.assert_allclose(
        sum_inputs["relative_capacity"], [[0.5, 0.25, 0.5], [0.5, 0.75, 0.5]]
    )
    for key in ["azimuth", "elevation"]:
        assert sum_inputs[key].shape == (3,)
        assert sum_inputs[key].dtype == np.float32
        assert ((sum_inputs[key] >= 0) & (sum_inputs[key] <= 1)).all()


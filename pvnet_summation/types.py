"""Types for summation samples and batches."""

from typing import Required, TypedDict

import numpy as np
import torch
from ocf_data_sampler.datasets import TensorBatch


class BaseSumSample[TArray](TypedDict, total=False):
    """Fields shared by summation samples and batches.

    Shapes describe one sample; collation adds a leading batch dimension.
    """

    # (time,), int64 POSIX seconds
    valid_times: Required[TArray]
    # (location, time), location capacity normalised by the national capacity at each time
    relative_capacity: Required[TArray]
    # (time,), national solar angles scaled to [0, 1]
    azimuth: Required[TArray]
    elevation: Required[TArray]
    # (time,), national generation normalised by capacity. Only needed for training
    target: TArray


class SumTensorBatch(BaseSumSample[torch.Tensor], total=False):
    """A batch of samples with the PVNet predictions, as taken by the summation model."""

    # (location, time, quantile)
    pvnet_outputs: Required[torch.Tensor]


class SumNumpySample(BaseSumSample[np.ndarray], total=False):
    """One summation sample with the PVNet inputs, before PVNet has been run."""

    # Collated PVNet batch with one row per location
    pvnet_inputs: Required[TensorBatch]

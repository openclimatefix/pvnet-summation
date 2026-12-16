"""Types for summation samples and batches."""

from typing import Required, TypedDict

import numpy as np
import torch


class SumBaseSample[TArray](TypedDict, total=False):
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


class SumNumpySample(SumBaseSample[np.ndarray], total=False):
    """One sample's summation inputs, before collation and without the PVNet predictions."""


class SumTensorBatch(SumBaseSample[torch.Tensor], total=False):
    """A batch of samples with the PVNet predictions, as taken by the summation model."""

    # (location, time, quantile)
    pvnet_outputs: Required[torch.Tensor]

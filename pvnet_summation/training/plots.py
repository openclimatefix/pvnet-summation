"""Plots logged during training"""
from collections.abc import Sequence

import matplotlib.pyplot as plt
import pandas as pd
import pylab
import torch
import wandb

from pvnet_summation.types import SumTensorBatch


def wandb_line_plot(
    x: Sequence[float],
    y: Sequence[float],
    xlabel: str,
    ylabel: str,
    title: str | None = None,
) -> wandb.plot.CustomChart:
    """Make a wandb line plot"""
    data = [[xi, yi] for xi, yi in zip(x, y)]
    table = wandb.Table(data=data, columns=[xlabel, ylabel])
    return wandb.plot.line(table, xlabel, ylabel, title=title)


def wandb_quantile_quantile_plot(
    quantiles: Sequence[float],
    fractions_below: Sequence[float],
) -> wandb.plot.CustomChart:
    """Plot the fraction of targets below each predicted quantile against perfect calibration"""
    # line_series cannot label the y-axis, so build a long-format table with a series column
    data = [[q, f, "Model"] for q, f in zip(quantiles, fractions_below)]
    data += [[q, q, "Perfect calibration"] for q in quantiles]
    xlabel, ylabel = "Target quantile", "Fraction below quantile"
    table = wandb.Table(data=data, columns=[xlabel, ylabel, "Series"])
    return wandb.plot.line(table, xlabel, ylabel, stroke="Series", title="Quantile-quantile plot")


def plot_sample_forecasts(
    batch: SumTensorBatch,
    y_hat: torch.Tensor,
    y_loc_sum: torch.Tensor,
    quantiles: list[float],
) -> plt.Figure:
    """Plot a batch of data and the forecast from that batch"""

    y = batch["target"].cpu().numpy()
    y_hat = y_hat.cpu().numpy()
    y_loc_sum = y_loc_sum.cpu().numpy()
    times_utc = batch["valid_times"].cpu().numpy()
    batch_size = y.shape[0]

    fig, axes = plt.subplots(4, 4, figsize=(16, 16))

    for i, ax in enumerate(axes.ravel()[:batch_size]):

        forecast_times = pd.to_datetime(times_utc[i], unit="s")

        ax.plot(forecast_times, y[i], marker=".", color="k", label=r"$y$")

        ax.plot(
            forecast_times,
            y_loc_sum[i], 
            marker=".",
            linestyle="-.",
            color="r",
            label=r"$\hat{y}_{loc-sum}$",
        )

        cm = pylab.get_cmap("twilight")
        for nq, q in enumerate(quantiles):
            ax.plot(
                forecast_times,
                y_hat[i, :, nq],
                color=cm(q),
                label=r"$\hat{y}$" + f"({q})",
                alpha=0.7,
            )

        ax.set_title(f"{forecast_times[0].date()}", fontsize="small")

        xticks = [t for t in forecast_times if t.minute == 0][::2]
        ax.set_xticks(ticks=xticks, labels=[f"{t.hour:02}" for t in xticks], rotation=90)
        ax.grid()

    axes[0, 0].legend(loc="best")

    if batch_size<16:
        for ax in axes.ravel()[batch_size:]:
            ax.axis("off")
    
    for ax in axes[-1, :]:
        ax.set_xlabel("Time (hour of day)")

    plt.suptitle("Normed generation output")
    plt.tight_layout()

    return fig

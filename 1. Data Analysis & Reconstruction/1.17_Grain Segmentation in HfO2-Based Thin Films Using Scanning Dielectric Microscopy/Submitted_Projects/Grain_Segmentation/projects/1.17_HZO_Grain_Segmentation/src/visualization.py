"""Display-only visualisations for the dataset-exploration phase."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile


def display_limits(image: np.ndarray, percentile_limits: tuple[float, float] = (1, 99)) -> tuple[float, float]:
    """Calculate robust display limits without changing ``image`` values."""
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return (0.0, 1.0)
    low, high = np.percentile(finite, percentile_limits)
    if low == high:
        low, high = float(finite.min()), float(finite.max())
    if low == high:
        high = low + 1.0
    return float(low), float(high)


def save_figure(figure: plt.Figure, output_path: Path | str, dpi: int = 180) -> Path:
    """Save a figure, creating its output directory, and return the path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return output_path


def plot_dataset_overview(inventory: pd.DataFrame) -> tuple[plt.Figure, np.ndarray]:
    """Plot image counts by material and channel from an inventory."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    inventory.groupby("material").size().sort_index().plot.bar(ax=axes[0], color="#4C78A8")
    axes[0].set(title="Images by material", xlabel="Material", ylabel="TIFF count")
    channel_counts = inventory.groupby("channel").size().sort_values(ascending=False)
    channel_counts.plot.bar(ax=axes[1], color="#F58518")
    axes[1].set(title="Images by channel", xlabel="Channel", ylabel="TIFF count")
    for axis in axes:
        axis.tick_params(axis="x", rotation=30)
    return figure, axes


def plot_position_channels(
    inventory: pd.DataFrame,
    material: str,
    position: str,
    channels: Iterable[str] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Show raw images for one location using per-image display percentiles."""
    subset = inventory.query("material == @material and position == @position")
    requested = list(channels) if channels is not None else subset["channel"].tolist()
    figure, axes = plt.subplots(1, len(requested), figsize=(4 * max(1, len(requested)), 4), squeeze=False, constrained_layout=True)
    for axis, channel in zip(axes.flat, requested):
        matches = subset[subset["channel"] == channel]
        if matches.empty or matches.iloc[0].get("error"):
            axis.set(title=f"{channel}\nmissing/unreadable")
            axis.axis("off")
            continue
        image = tifffile.imread(matches.iloc[0]["path"])
        low, high = display_limits(image)
        display = axis.imshow(image, cmap="gray", vmin=low, vmax=high)
        figure.colorbar(display, ax=axis, fraction=0.046, pad=0.04, label="stored intensity")
        axis.set(title=f"{channel}\ndisplay: p1–p99", xticks=[], yticks=[])
    figure.suptitle(f"{material} — {position}", y=1.03)
    return figure, axes


def plot_preprocessing_comparison(
    original: np.ndarray,
    processed: dict[str, np.ndarray],
    title: str,
) -> tuple[plt.Figure, np.ndarray]:
    """Compare a raw image with named experimental transforms and colorbars."""
    images = {"Original (display p1–p99)": original, **processed}
    figure, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 4), squeeze=False, constrained_layout=True)
    for axis, (name, image) in zip(axes.flat, images.items()):
        low, high = display_limits(image) if name.startswith("Original") else (float(np.nanmin(image)), float(np.nanmax(image)))
        if low == high:
            high = low + 1
        display = axis.imshow(image, cmap="viridis", vmin=low, vmax=high)
        figure.colorbar(display, ax=axis, fraction=0.046, pad=0.04)
        axis.set(title=name, xticks=[], yticks=[])
    figure.suptitle(title, y=1.03)
    return figure, axes


def plot_correlation_heatmap(matrix: pd.DataFrame, title: str) -> tuple[plt.Figure, plt.Axes]:
    """Plot a labelled correlation matrix with a fixed [-1, 1] scale."""
    figure, axis = plt.subplots(figsize=(5.5, 4.8), constrained_layout=True)
    image = axis.imshow(matrix.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    figure.colorbar(image, ax=axis, label="Pearson correlation")
    axis.set(xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
             yticks=range(len(matrix.index)), yticklabels=matrix.index, title=title)
    axis.tick_params(axis="x", rotation=30)
    for row in range(len(matrix.index)):
        for column in range(len(matrix.columns)):
            axis.text(column, row, f"{matrix.iloc[row, column]:.2f}", ha="center", va="center", fontsize=8)
    return figure, axis


def plot_quality_indicators(quality: pd.DataFrame) -> tuple[plt.Figure, np.ndarray]:
    """Plot descriptive contrast and high-frequency variation by channel."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for channel, subset in quality.groupby("channel", sort=True):
        axes[0].scatter(subset["robust_contrast_p99_p1"], subset["estimated_high_frequency_noise_mad"], label=channel)
        axes[1].scatter(subset["row_mean_variation"], subset["column_mean_variation"], label=channel)
    axes[0].set(title="Contrast versus high-frequency variation", xlabel="p99 − p1", ylabel="MAD residual estimate")
    axes[1].set(title="Row/column mean variation", xlabel="row variation", ylabel="column variation")
    axes[1].legend(title="Channel", frameon=False)
    return figure, axes


def plot_material_montage(
    inventory: pd.DataFrame,
    material: str,
    channels: Iterable[str],
) -> tuple[plt.Figure, np.ndarray]:
    """Show positions as rows and channels as columns for one material."""
    positions = sorted(inventory.loc[inventory["material"] == material, "position"].unique())
    channels = list(channels)
    figure, axes = plt.subplots(len(positions), len(channels), figsize=(3.1 * len(channels), 3.1 * len(positions)), squeeze=False, constrained_layout=True)
    for row, position in enumerate(positions):
        subset = inventory.query("material == @material and position == @position")
        for column, channel in enumerate(channels):
            axis = axes[row, column]
            matches = subset[subset["channel"] == channel]
            if not matches.empty and not matches.iloc[0].get("error"):
                image = tifffile.imread(matches.iloc[0]["path"])
                low, high = display_limits(image)
                axis.imshow(image, cmap="gray", vmin=low, vmax=high)
            else:
                axis.text(0.5, 0.5, "missing", ha="center", va="center")
            axis.set(xticks=[], yticks=[])
            if row == 0:
                axis.set_title(channel)
            if column == 0:
                axis.set_ylabel(position)
    figure.suptitle(f"{material}: raw images, independently scaled for display", y=1.01)
    return figure, axes


def plot_intensity_histograms(inventory: pd.DataFrame, bins: int = 64) -> tuple[plt.Figure, np.ndarray]:
    """Plot raw intensity distributions grouped by channel."""
    channels = sorted(inventory["channel"].dropna().unique())
    figure, axes = plt.subplots(1, len(channels), figsize=(4 * max(1, len(channels)), 3.5), squeeze=False, constrained_layout=True)
    for axis, channel in zip(axes.flat, channels):
        for record in inventory.loc[inventory["channel"] == channel].to_dict("records"):
            if not record.get("error"):
                image = tifffile.imread(record["path"])
                axis.hist(image.ravel(), bins=bins, density=True, histtype="step", alpha=0.65, label=f"{record['material']} {record['position']}")
        axis.set(title=channel, xlabel="Raw stored intensity", ylabel="Density")
    axes.flat[-1].legend(fontsize=6, frameon=False, loc="upper right")
    return figure, axes


def plot_basic_statistics(inventory: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Compare raw per-image means and standard deviations by channel."""
    figure, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for channel, subset in inventory.groupby("channel", sort=True):
        axis.scatter(subset["mean"], subset["std"], label=channel, s=48, alpha=0.8)
    axis.set(title="Raw image summary statistics", xlabel="Mean intensity", ylabel="Standard deviation")
    axis.legend(title="Channel", frameon=False)
    return figure, axis

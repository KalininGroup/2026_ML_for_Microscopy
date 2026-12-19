"""Renders all scan channels with histograms and a 16-bit PNG of Amplitude2.

Run: python -m src.visualization.previews.main_scan → dataset_preview/scan/"""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.data.loading import AGENT_CHANNEL, PREVIEW, ROOT, load_scan, normalize
from src.visualization.style import save


def to_uint16(image: np.ndarray) -> np.ndarray:
    """Min-max scale to the full 16-bit range."""
    return np.round(normalize(image) * np.iinfo(np.uint16).max).astype(np.uint16)


def plot_channels(scan: dict[str, np.ndarray]) -> plt.Figure:
    fig, axes = plt.subplots(2, len(scan), figsize=(3.2 * len(scan), 6.2))
    for (name, channel), img_ax, hist_ax in zip(scan.items(), *axes):
        low, high = np.percentile(channel, [1, 99])
        img_ax.imshow(channel, cmap="gray", vmin=low, vmax=high)
        img_ax.set_title(f"{name}{'  (agent)' if name == AGENT_CHANNEL else ''}")
        img_ax.axis("off")
        hist_ax.hist(channel.ravel(), bins=100, range=(low, high), color="gray")
        hist_ax.set_yticks([])
        hist_ax.tick_params(labelsize=7)
    fig.suptitle("Scan channels (raw values, display clipped to 1st–99th percentile)")
    return fig


def main() -> None:
    scan = load_scan()
    save(plot_channels(scan), "scan/channels.png")
    path = PREVIEW / "scan" / "amplitude2_16bit.png"
    Image.fromarray(to_uint16(scan[AGENT_CHANNEL])).save(path)
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Rebuild the three-map example in docs/summary-draft.md from the cAFM replay."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from transfer_benchmark import CAFM, ROOT, data
from novelty import run_checked
from transfer import ReferenceGuard, TipReplay
from twin import ArrayTwin


@plt.rc_context({"font.size": 12, "text.color": "#122C43", "axes.labelcolor": "#122C43",
                 "axes.edgecolor": "#BBCACF", "ytick.color": "#122C43"})
def build_maps():
    image, spectra, voltage = data(CAFM)
    band = (voltage >= 1.0) & (voltage <= 1.25)

    def log_current(curve):
        return float(np.log10(max(curve[band].mean(), 1e-13)))

    # Paired replays use the fixed schedule in the illustration, not the adaptive table.
    def replay(guard):
        twin = ArrayTwin(image, spectra, voltage)
        sensor = TipReplay(twin, onset=15, gain=0.1, seed=0, jitter=0.05)
        return run_checked(sensor, log_current, "spread", seed=0, guard=guard)

    local = replay(None)
    guard = ReferenceGuard(interval=8)
    checked = replay(guard)
    if (len(local.roles), local.used[14:].sum(), guard.alarm) != (50, 36, 20) or checked.used[14:].any():
        raise ValueError("Replay changed. Check the onset, retained readings and stop in the caption.")
    np.testing.assert_array_equal(local.measured[:10], checked.measured[:10])
    panels = (
        ("Recorded target + inserts", local.truth),
        ("Local checks • 50 calls", local.prediction),
        ("With references • 20 calls", checked.prediction),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.15), layout="constrained")
    for ax, (title, values) in zip(axes, panels):
        rows, cols = local.coords.T
        grid = np.full((int(np.ptp(rows)) + 1, int(np.ptp(cols)) + 1), np.nan)
        grid[rows - rows.min(), cols - cols.min()] = values
        im = ax.imshow(grid, cmap="viridis", vmin=-12, vmax=-9.8)
        ax.set_title(title, fontweight="bold", fontsize=12)
        ax.set_axis_off()
    fig.colorbar(im, ax=axes, label="log₁₀ current (A)", shrink=0.83)
    path = ROOT / "results" / "summary-maps.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"{path.name}: 36 affected readings retained locally, 0 after stopping at call 20")


if __name__ == "__main__":
    build_maps()

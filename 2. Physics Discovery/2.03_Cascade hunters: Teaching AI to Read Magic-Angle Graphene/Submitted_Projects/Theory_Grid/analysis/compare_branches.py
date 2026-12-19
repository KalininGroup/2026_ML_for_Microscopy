from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from run_qmc import load_result
from run_solver import result_file
from samples import SAMPLES

from cascade_sol.config import BranchConfig, MaterialConfig
from cascade_sol.data.branches import (
    arrival_filling,
    far_branch_motion_mev,
    lower_branch_mev,
    pinned_windows,
    reset_fillings,
    sharpen,
    splitting_mev,
    upper_branch_mev,
)
from cascade_sol.data.sources import CascadeMap, load_computed, load_ipt, load_qmc

ANALYSIS_FOLDER = Path(__file__).parent
CONFIG = BranchConfig()
FULL_FILLING = 4
NARROWEST_WINDOW = 0.1
IPT_WITH_QMC_PARAMETERS = "th1.06_xi10_eps6"


def main() -> None:
    maps = {
        "Choi 2021": SAMPLES["Choi 2021"].load(),
        "Wong 2020": SAMPLES["Wong 2020"].load(),
        "Oh 2021, same device": SAMPLES["Oh 2021"].load(),
        "IPT fitted to Wong and Oh, ε = 7.4": load_computed(result_file(7.4)),
        "QMC, ε = 6": load_result(MaterialConfig()),
        "QMC, ε = 6, 0.4 % strain": load_result(MaterialConfig(strain_percent=0.4)),
    }
    other_theories = {
        "IPT fitted to Choi, ε = 11.6": load_computed(result_file(11.6)),
        "IPT, ε = 6": load_ipt(IPT_WITH_QMC_PARAMETERS),
        "QMC of the dataset, ε = 6": load_qmc("11.6 K"),
    }
    for title, source in (maps | other_theories).items():
        print_features(title, source)
    draw_figure(maps)


def print_features(title: str, source: CascadeMap) -> None:
    windows = [
        f"{start:.2f} to {end:.2f}"
        for start, end in pinned_windows(source, CONFIG)
        if 0 < start < end - NARROWEST_WINDOW and end <= FULL_FILLING
    ]
    resets = [f"{filling:.2f}" for filling in reset_fillings(source, CONFIG) if 0.5 < filling < 3.9]
    print(f"{title}: splitting {splitting_mev(source, CONFIG):.0f} meV")
    print(f"    first branch arrives at {arrival_filling(source, CONFIG):.2f}")
    print(f"    branch across the gap moves by {far_branch_motion_mev(source, CONFIG):.1f} meV")
    print(f"    pinned {', '.join(windows)}")
    print(f"    resets {', '.join(resets)}")


def draw_figure(maps: dict[str, CascadeMap]) -> None:
    plt.style.use(ANALYSIS_FOLDER / "figures.mplstyle")
    figure, axes = plt.subplots(2, 3, figsize=(10, 6.4), sharex=True, sharey=True)
    for axis, (title, source) in zip(axes.flat, maps.items(), strict=True):
        axis.set_title(title)
        draw_map(axis, source)
        draw_splitting(axis, source)
    axes[0, 0].set(
        xlim=(-FULL_FILLING, FULL_FILLING),
        ylim=(-CONFIG.flat_band_limit_mev, CONFIG.flat_band_limit_mev),
        xticks=range(-FULL_FILLING, FULL_FILLING + 1),
    )
    figure.supxlabel("filling ν")
    figure.supylabel("energy from the Fermi level (meV)")
    figure.tight_layout()
    figure.savefig(ANALYSIS_FOLDER / "figures" / "branches.png")


def draw_map(axis: plt.Axes, source: CascadeMap) -> None:
    image = sharpen(source, CONFIG)
    in_flat_bands = np.abs(source.energy_mev) < CONFIG.flat_band_limit_mev
    below_full_filling = np.abs(source.filling) < 3.8
    darkest_value = np.quantile(image[np.ix_(in_flat_bands, below_full_filling)], 0.985)
    axis.pcolormesh(
        source.filling,
        source.energy_mev,
        image,
        vmin=0,
        vmax=darkest_value,
        cmap="Blues",
        rasterized=True,
    )
    axis.axhline(0, color="#999999", linewidth=0.6)


def draw_splitting(axis: plt.Axes, source: CascadeMap) -> None:
    neutral = np.abs(source.filling).argmin()
    upper = upper_branch_mev(source, CONFIG)[neutral]
    lower = lower_branch_mev(source, CONFIG)[neutral]
    arrow = {"arrowstyle": "<->", "color": "C1", "linewidth": 2, "shrinkA": 0, "shrinkB": 0}
    axis.annotate("", (0, upper), (0, lower), arrowprops=arrow)
    axis.text(0.15, 36, f"{splitting_mev(source, CONFIG):.0f} meV", weight="bold")


if __name__ == "__main__":
    main()

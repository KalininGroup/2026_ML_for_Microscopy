from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from placement import Placement, level_splitting_mev_per_percent, splitting_terms
from readings import WAYS_TO_READ, Features, Range, measure
from run_qmc import SCANNED_STRAINS_PERCENT, SPLITTING_SCAN, load_result
from samples import SAMPLES
from whole_maps import Similarities

from cascade_sol.data.branches import splitting_mev

ANALYSIS_FOLDER = Path(__file__).parent
THEORY_COLOUR = "#666666"
EXPECTED_EPS = 6
DRAWN_EPS = (3.5, 22)
IPT_POSITIONS = (-0.14, -0.12, -0.10, -0.08)
IN_POINTS = {"textcoords": "offset points"}
ON_WHITE = {"bbox": {"facecolor": "white", "edgecolor": "none", "pad": 1}}
LABEL_SIDES = {"Oh 2021": "left", "Wong 2020": "right"}
STYLES = {
    "Oh 2021": {"color": "C0"},
    "Wong 2020": {"color": "C1"},
    "Wong 2020, device B": {"color": "C1", "linestyle": "--", "markerfacecolor": "white"},
    "Choi 2021": {"color": "C2"},
}


def draw_figure(
    sample_features: dict[str, Features],
    scan_features: list[Features],
    placements: dict[str, Placement],
    similarities: dict[str, Similarities],
    splitting_law: np.ndarray,
) -> None:
    plt.style.use(ANALYSIS_FOLDER / "figures.mplstyle")
    figure, (strain_axis, similarity_axis, eps_axis) = plt.subplots(
        1, 3, figsize=(13, 4.3), layout="constrained"
    )
    draw_far_branches(strain_axis, sample_features, scan_features)
    draw_similarities(similarity_axis, similarities)
    draw_splitting_law(eps_axis, splitting_law)
    draw_placed_samples(eps_axis, sample_features, placements)
    figure.savefig(ANALYSIS_FOLDER / "figures" / "samples.png")


def draw_far_branches(
    axis: plt.Axes, sample_features: dict[str, Features], scan_features: list[Features]
) -> None:
    strains_percent = np.array(SCANNED_STRAINS_PERCENT)
    level_splittings = level_splitting_mev_per_percent() * strains_percent
    axis.plot(strains_percent, level_splittings, color=THEORY_COLOUR, linewidth=1)
    lowest_readable_mev = max(config.far_branch_energies_mev[0] for config in WAYS_TO_READ)
    for strain_percent, level_splitting, features in zip(
        strains_percent, level_splittings, scan_features, strict=True
    ):
        if level_splitting > lowest_readable_mev:
            energy = features.far_branch_energy_mev
            draw_point(axis, strain_percent, energy, {"color": THEORY_COLOUR})
    for name, sample in SAMPLES.items():
        if sample.stated_strain_percent is not None:
            energy = sample_features[name].far_branch_energy_mev
            draw_point(axis, sample.stated_strain_percent, energy, STYLES[name])
            point = (sample.stated_strain_percent, energy.median)
            axis.annotate(name, point, (8, -12), **IN_POINTS, **ON_WHITE)
    axis.set_title("The far branch measures the strain")
    axis.set(xlabel="stated or computed strain (%)", ylabel="energy of the far branch (meV)")
    axis.set(xlim=(0, 0.55), ylim=(0, 30))


def draw_similarities(axis: plt.Axes, similarities: dict[str, Similarities]) -> None:
    for ipt_position, (name, found_similarities) in zip(
        IPT_POSITIONS, similarities.items(), strict=True
    ):
        to_strain_scan, to_best_ipt = found_similarities
        medians = [found.median for found in to_strain_scan]
        axis.plot(SCANNED_STRAINS_PERCENT, medians, "o", **({"linestyle": "-"} | STYLES[name]))
        draw_point(axis, ipt_position, to_best_ipt, STYLES[name])
        axis.annotate(name, (SCANNED_STRAINS_PERCENT[-1], medians[-1]), (9, -4), **IN_POINTS)
    axis.set_xticks(
        [np.mean(IPT_POSITIONS), *SCANNED_STRAINS_PERCENT],
        ["best\nIPT", *map(str, SCANNED_STRAINS_PERCENT)],
    )
    axis.set_title("Whole maps pick the same strain")
    axis.set(xlabel="strain in the QMC calculation (%)", ylabel="correlation with the sample")


def draw_splitting_law(axis: plt.Axes, splitting_law: np.ndarray) -> None:
    drawn_eps = np.array(DRAWN_EPS)
    shades = plt.colormaps["Greys"](np.linspace(0.35, 0.9, len(SCANNED_STRAINS_PERCENT)))
    colours = dict(zip(SCANNED_STRAINS_PERCENT, shades, strict=True))
    for strain_percent, colour in colours.items():
        line = splitting_terms(strain_percent, drawn_eps) @ splitting_law
        axis.plot(1 / drawn_eps, line, color=colour, linewidth=1)
        right_end = (1 / drawn_eps[-1], line[-1])
        axis.annotate(f"{strain_percent:g} %", right_end, (4, -3), **IN_POINTS)
    for material in SPLITTING_SCAN:
        splitting = measure(splitting_mev, [load_result(material)]).median
        colour = colours[material.strain_percent]
        axis.plot(1 / material.eps, splitting, "o", color=colour, markersize=4)
    ticks = np.unique([material.eps for material in SPLITTING_SCAN])
    axis.set_xticks(1 / ticks, [f"{eps:g}" for eps in ticks])
    axis.set_title("At a known strain, the splitting measures ε")
    axis.set(xlabel="dielectric constant ε (even in 1/ε)", ylabel="splitting at ν = 0 (meV)")
    axis.set(xlim=1 / drawn_eps, ylim=(0, 80))


def draw_placed_samples(
    axis: plt.Axes, sample_features: dict[str, Features], placements: dict[str, Placement]
) -> None:
    axis.axvline(1 / EXPECTED_EPS, color=THEORY_COLOUR, linewidth=1, linestyle=":")
    for name, sample in SAMPLES.items():
        if sample.site == "AA":
            splitting = sample_features[name].splitting_mev
            eps = placements[name].eps
            ends = [1 / eps.low, 1 / eps.high]
            axis.plot(ends, [splitting.median] * 2, color=STYLES[name]["color"])
            draw_point(axis, 1 / eps.median, splitting, STYLES[name])
            above = (1 / eps.median, splitting.high)
            axis.annotate(name, above, (0, 8), ha=LABEL_SIDES[name], **IN_POINTS, **ON_WHITE)


def draw_point(axis: plt.Axes, position: float, height: Range, style: dict[str, str]) -> None:
    axis.plot([position] * 2, [height.low, height.high], color=style["color"])
    axis.plot(position, height.median, "o", markersize=8, **style)

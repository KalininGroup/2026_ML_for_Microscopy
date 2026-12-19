import pathlib
import sys
import zlib

import matplotlib
import PIL.Image
import matplotlib.pyplot as pyplot
import numpy
import pandas

PAPER_DIRECTORY_PATH = pathlib.Path(__file__).resolve().parent
SUBMISSION_DIRECTORY_PATH = PAPER_DIRECTORY_PATH.parent
RESULTS_DIRECTORY_PATH = SUBMISSION_DIRECTORY_PATH / "results"
IMAGES_DIRECTORY_PATH = SUBMISSION_DIRECTORY_PATH.parent / "Images"
FIGURES_DIRECTORY_PATH = PAPER_DIRECTORY_PATH / "figures"
GENERATED_DIRECTORY_PATH = PAPER_DIRECTORY_PATH / "generated"
sys.path.insert(0, str(SUBMISSION_DIRECTORY_PATH / "starter_kit"))
import scar

GLOBAL_RANDOM_SEED = 2026
PATTERN_NAMES = ["pixel_dropouts", "afm_scan", "stem_mixed", "random_rows_30_percent", "regular_rows_keep_every_fourth"]
PATTERN_LABELS = {
    "pixel_dropouts": "Pixel runs",
    "afm_scan": "AFM scars",
    "stem_mixed": "Mixed holes",
    "random_rows_30_percent": "Random rows",
    "regular_rows_keep_every_fourth": "Every 4th row",
}
EVALUATION_PATTERNS = {
    "random_rows_30_percent": [("random_rows", {"fraction": 0.3})],
    "regular_rows_keep_every_fourth": [("regular_rows", {"interval": 4, "keep_every": True})],
    "pixel_dropouts": list(scar.RECIPES["pixel_dropouts"]),
    "afm_scan": list(scar.RECIPES["afm_scan"]),
    "stem_mixed": list(scar.RECIPES["stem_mixed"]),
}
METHOD_SOURCES = {
    "Interpolation": ("interpolation", None),
    "LaMa (scratch)": ("lama", None),
    "Fusion (LaMa)": ("fusion", "fusion"),
    "Blind-spot (stacked)": ("blind_spot_stacked", None),
    "Blind-spot (U-Net)": ("blind_spot_unet", None),
    "Big-LaMa, L1": ("big_lama_l1", None),
    "Big-LaMa, texture": ("big_lama", None),
    "Fusion (Big-LaMa), L1": ("fusion_big_lama_l1", "fusion"),
    "Fusion (Big-LaMa), texture": ("fusion_big_lama", "fusion"),
}
MAIN_METHOD_NAME = "Fusion (Big-LaMa), texture"
SEQUENCE_LABELS = {
    "sicm_two_digit_series": "Two-digit$^\\dagger$",
    "sicm_2020_session_2020-06-04": "2020-06-04",
    "sicm_2022_session_2022-04-14": "2022-04-14",
    "sicm_2022_session_2022-04-20": "2022-04-20",
}
NEUTRAL_COLOR = "#8c8c8c"
SERIES_COLORS = {"Fusion (Big-LaMa), texture": "#257de0", "Fusion (Big-LaMa), L1": "#f47230", "Big-LaMa, texture": "#00b894", "Interpolation": NEUTRAL_COLOR}
TEXT_PRIMARY_COLOR = "#191919"
TEXT_SECONDARY_COLOR = "#666666"
GRID_COLOR = "#e4e4e4"


def identify_validation_sequence(file_name: str) -> str:
    if file_name.startswith(("2020-", "2022-")):
        return f"sicm_{file_name[:4]}_session_{file_name[:10]}"
    return "sicm_two_digit_series"


def load_method_table(directory_name: str, method_filter: str | None) -> pandas.DataFrame:
    table = pandas.read_csv(RESULTS_DIRECTORY_PATH / directory_name / "validation_metrics_per_image.csv")
    if method_filter is not None:
        table = table[table.method_name == method_filter]
    table = table.copy()
    table["sequence_identifier"] = table.file_name.map(identify_validation_sequence)
    assert len(table) == 415, (directory_name, len(table))
    return table.reset_index(drop=True)


def load_normalized_image(image_file_path: pathlib.Path) -> numpy.ndarray:
    raw_image = numpy.asarray(scar.read_image(image_file_path))
    single_channel_image = raw_image[..., 0] if raw_image.ndim == 3 else raw_image
    return (single_channel_image / numpy.iinfo(single_channel_image.dtype).max).astype(numpy.float32)


def build_evaluation_mask(file_name: str, pattern_name: str, image_shape: tuple[int, int]) -> numpy.ndarray:
    mask_seed = zlib.crc32(f"{GLOBAL_RANDOM_SEED}|evaluation|{file_name}|{pattern_name}".encode("utf-8"))
    return scar.make_mask(image_shape, EVALUATION_PATTERNS[pattern_name], seed=mask_seed)


def format_number(value: float, digits: int) -> str:
    return "--" if pandas.isna(value) else f"{value:.{digits}f}"


def bold_if(text: str, condition: bool) -> str:
    return f"\\textbf{{{text}}}" if condition else text


def write_overall_table(method_tables: dict[str, pandas.DataFrame]) -> None:
    columns = [("PSNR", 2, True, 1.0), ("SSIM", 3, True, 1.0), ("MSE", 2, False, 1e4), ("spectrum_error", 3, False, 1.0), ("distribution_distance", 2, False, 1e3), ("gradient_Pearson", 3, True, 1.0)]
    short_labels = {"Interpolation": "Interpolation", "LaMa (scratch)": "LaMa, scratch", "Fusion (LaMa)": "Fusion (LaMa)", "Blind-spot (stacked)": "Blind-spot, stacked", "Blind-spot (U-Net)": "Blind-spot, U-Net", "Big-LaMa, L1": "Big-LaMa, L1", "Big-LaMa, texture": "Big-LaMa, tex.", "Fusion (Big-LaMa), L1": "Fusion (BL), L1", MAIN_METHOD_NAME: "\\textbf{Fusion (BL), tex.}"}
    means = pandas.DataFrame({method_name: table.reindex(columns=[column[0] for column in columns]).mean() for method_name, table in method_tables.items()}).T
    best_values = {column_name: (means[column_name].max() if higher_is_better else means[column_name].min()) for column_name, _, higher_is_better, _ in columns}
    lines = []
    for method_name, row in means.iterrows():
        cells = [bold_if(format_number(row[column_name] * scale, digits), not pandas.isna(row[column_name]) and numpy.isclose(row[column_name], best_values[column_name])) for column_name, digits, _, scale in columns]
        lines.append(f"{short_labels[method_name]} & " + " & ".join(cells) + " \\\\")
        if method_name in ("Interpolation", "Blind-spot (U-Net)"):
            lines.append("\\midrule")
    (GENERATED_DIRECTORY_PATH / "table_overall_rows.tex").write_text("\n".join(lines) + "\n")


def write_sequence_table(method_tables: dict[str, pandas.DataFrame]) -> None:
    main_table = method_tables[MAIN_METHOD_NAME]
    interpolation_table = method_tables["Interpolation"]
    big_lama_table = method_tables["Big-LaMa, texture"]
    big_lama_uncertainty = pandas.read_csv(RESULTS_DIRECTORY_PATH / "big_lama" / "uncertainty_by_sequence.csv").set_index("held-out sequence")
    lines = []
    for sequence_identifier, sequence_label in SEQUENCE_LABELS.items():
        selection = main_table.sequence_identifier == sequence_identifier
        image_count = main_table[selection].file_name.nunique()
        interpolation_psnr = interpolation_table[interpolation_table.sequence_identifier == sequence_identifier].PSNR.mean()
        big_lama_psnr = big_lama_table[big_lama_table.sequence_identifier == sequence_identifier].PSNR.mean()
        main_psnr = main_table[selection].PSNR.mean()
        cells = [str(image_count), f"{interpolation_psnr:.2f}", f"{big_lama_psnr:.2f}", f"\\textbf{{{main_psnr:.2f}}}", f"{main_table[selection].coverage_90.mean():.3f}", f"{main_table[selection].uncertainty_vs_error_Pearson.mean():.3f}", f"{big_lama_uncertainty.loc[sequence_identifier, 'coverage_90']:.3f}"]
        lines.append(f"{sequence_label} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    overall_cells = [str(main_table.file_name.nunique()), f"{interpolation_table.PSNR.mean():.2f}", f"{big_lama_table.PSNR.mean():.2f}", f"\\textbf{{{main_table.PSNR.mean():.2f}}}", f"{main_table.coverage_90.mean():.3f}", f"{main_table.uncertainty_vs_error_Pearson.mean():.3f}", f"{big_lama_uncertainty.loc['all pairs', 'coverage_90']:.3f}"]
    lines.append("All (415 pairs) & " + " & ".join(overall_cells) + " \\\\")
    (GENERATED_DIRECTORY_PATH / "table_sequence_rows.tex").write_text("\n".join(lines) + "\n")


def write_number_macros(method_tables: dict[str, pandas.DataFrame], missing_fractions: dict[str, float]) -> None:
    main_table = method_tables[MAIN_METHOD_NAME]
    interpolation_by_pattern = method_tables["Interpolation"].groupby("pattern_name").PSNR.mean()
    main_by_pattern = main_table.groupby("pattern_name").PSNR.mean()
    main_spectrum_error = main_table.spectrum_error.mean()
    l1_fusion_spectrum_error = method_tables["Fusion (Big-LaMa), L1"].spectrum_error.mean()
    main_coverage_by_pattern = main_table.groupby("pattern_name").coverage_90.mean()
    main_pearson_by_pattern = main_table.groupby("pattern_name").uncertainty_vs_error_Pearson.mean()
    macros = {
        "MainPSNR": f"{main_table.PSNR.mean():.2f}",
        "MainSSIM": f"{main_table.SSIM.mean():.3f}",
        "InterpPSNR": f"{method_tables['Interpolation'].PSNR.mean():.2f}",
        "BestPSNR": f"{method_tables['Fusion (Big-LaMa), L1'].PSNR.mean():.2f}",
        "MainGainOverInterp": f"{main_table.PSNR.mean() - method_tables['Interpolation'].PSNR.mean():.2f}",
        "MainGainMixedHoles": f"{main_by_pattern['stem_mixed'] - interpolation_by_pattern['stem_mixed']:.1f}",
        "MainSpectrum": f"{main_spectrum_error:.3f}",
        "LOneFusionSpectrum": f"{l1_fusion_spectrum_error:.3f}",
        "SpectrumReduction": f"{100 * (1 - main_spectrum_error / l1_fusion_spectrum_error):.0f}",
        "TexturePSNRCost": f"{method_tables['Fusion (Big-LaMa), L1'].PSNR.mean() - main_table.PSNR.mean():.2f}",
        "InterpSpectrum": f"{method_tables['Interpolation'].spectrum_error.mean():.3f}",
        "BigLamaTextureSpectrum": f"{method_tables['Big-LaMa, texture'].spectrum_error.mean():.3f}",
        "MainCoverage": f"{main_table.coverage_90.mean():.3f}",
        "MainUncPearson": f"{main_table.uncertainty_vs_error_Pearson.mean():.3f}",
        "MainCoverageMin": f"{main_coverage_by_pattern.min():.3f}",
        "MainCoverageMax": f"{main_coverage_by_pattern.max():.3f}",
        "MainUncPearsonMin": f"{main_pearson_by_pattern.min():.2f}",
        "MainUncPearsonMax": f"{main_pearson_by_pattern.max():.2f}",
        "MainSampleMeanPSNR": f"{main_table.sample_mean_PSNR.mean():.2f}",
        "EveryFourthMissing": f"{100 * missing_fractions['regular_rows_keep_every_fourth']:.0f}",
        "FusionLOneEveryFourth": f"{method_tables['Fusion (Big-LaMa), L1'].groupby('pattern_name').PSNR.mean()['regular_rows_keep_every_fourth']:.2f}",
        "InterpEveryFourth": f"{interpolation_by_pattern['regular_rows_keep_every_fourth']:.2f}",
        "MainEveryFourth": f"{main_by_pattern['regular_rows_keep_every_fourth']:.2f}",
    }
    (GENERATED_DIRECTORY_PATH / "numbers.tex").write_text("".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()))


def style_axis(axis: matplotlib.axes.Axes) -> None:
    for spine_name in ("top", "right"):
        axis.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        axis.spines[spine_name].set_color(TEXT_SECONDARY_COLOR)
        axis.spines[spine_name].set_linewidth(0.6)
    axis.tick_params(colors=TEXT_SECONDARY_COLOR, labelcolor=TEXT_PRIMARY_COLOR, width=0.6, length=2.5)
    axis.grid(axis="x", color=GRID_COLOR, linewidth=0.6)
    axis.set_axisbelow(True)


def make_pattern_figure(method_tables: dict[str, pandas.DataFrame]) -> None:
    pattern_positions = numpy.arange(len(PATTERN_NAMES))[::-1]
    interpolation_by_pattern = method_tables["Interpolation"].groupby("pattern_name").PSNR.mean().loc[PATTERN_NAMES]
    main_table = method_tables[MAIN_METHOD_NAME]
    figure, axes = pyplot.subplots(1, 3, figsize=(7.1, 1.6), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0], "wspace": 0.12})
    gain_method_names = ["Big-LaMa, texture", "Fusion (Big-LaMa), L1", MAIN_METHOD_NAME]
    offsets = {"Big-LaMa, texture": 0.22, "Fusion (Big-LaMa), L1": 0.0, MAIN_METHOD_NAME: -0.22}
    axes[0].axvline(0.0, color=NEUTRAL_COLOR, linewidth=0.9, linestyle="--")
    for method_name in gain_method_names:
        gains = method_tables[method_name].groupby("pattern_name").PSNR.mean().loc[PATTERN_NAMES] - interpolation_by_pattern
        axes[0].scatter(gains.values, pattern_positions + offsets[method_name], s=22, color=SERIES_COLORS[method_name], edgecolor="white", linewidth=0.8, zorder=3, label=method_name.replace(", texture", " (texture)").replace(", L1", " (L1)").replace("Fusion (Big-LaMa) (texture)", "Main: Fusion (Big-LaMa)"))
    axes[0].set_yticks(pattern_positions, [PATTERN_LABELS[pattern_name] for pattern_name in PATTERN_NAMES], fontsize=7)
    axes[0].set_xlabel("PSNR gain over interpolation (dB)", fontsize=7, color=TEXT_PRIMARY_COLOR)
    axes[0].set_title("(a) Accuracy on missing pixels", fontsize=7.5, loc="left", color=TEXT_PRIMARY_COLOR)
    spectrum_method_names = ["Interpolation", "Big-LaMa, texture", "Fusion (Big-LaMa), L1", MAIN_METHOD_NAME]
    spectrum_offsets = {"Interpolation": 0.27, "Big-LaMa, texture": 0.09, "Fusion (Big-LaMa), L1": -0.09, MAIN_METHOD_NAME: -0.27}
    for method_name in spectrum_method_names:
        spectrum_errors = method_tables[method_name].groupby("pattern_name").spectrum_error.mean().loc[PATTERN_NAMES]
        axes[1].scatter(spectrum_errors.values, pattern_positions + spectrum_offsets[method_name], s=22, color=SERIES_COLORS[method_name], edgecolor="white", linewidth=0.8, zorder=3, marker="D" if method_name == "Interpolation" else "o")
    axes[1].set_xscale("log")
    axes[1].xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.02, 0.05, 0.1, 0.2, 0.4]))
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda tick_value, tick_position: f"{tick_value:g}"))
    axes[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[1].set_xlim(0.012, 0.6)
    axes[1].set_yticks(pattern_positions, [])
    axes[1].set_xlabel("spectrum error (log; lower = more realistic)", fontsize=7, color=TEXT_PRIMARY_COLOR)
    axes[1].set_title("(b) Physical plausibility", fontsize=7.5, loc="left", color=TEXT_PRIMARY_COLOR)
    coverage_by_pattern = main_table.groupby("pattern_name").coverage_90.mean().loc[PATTERN_NAMES]
    coverage_spread = main_table.groupby(["pattern_name", "sequence_identifier"]).coverage_90.mean().unstack()
    axes[2].axvline(0.9, color=NEUTRAL_COLOR, linewidth=0.9, linestyle="--")
    axes[2].text(0.903, pattern_positions.max() + 0.45, "ideal 0.90", fontsize=6, color=TEXT_SECONDARY_COLOR, va="center")
    for pattern_position, pattern_name in zip(pattern_positions, PATTERN_NAMES):
        sequence_values = coverage_spread.loc[pattern_name]
        axes[2].plot([sequence_values.min(), sequence_values.max()], [pattern_position, pattern_position], color=SERIES_COLORS[MAIN_METHOD_NAME], alpha=0.35, linewidth=2.0, solid_capstyle="round", zorder=2)
    axes[2].scatter(coverage_by_pattern.values, pattern_positions, s=24, color=SERIES_COLORS[MAIN_METHOD_NAME], edgecolor="white", linewidth=0.8, zorder=3)
    axes[2].set_yticks(pattern_positions, [])
    axes[2].set_xlim(0.70, 0.99)
    axes[2].set_xticks([0.7, 0.8, 0.9])
    axes[2].set_xlabel("coverage_90 (bar: range over held-out seq.)", fontsize=7, color=TEXT_PRIMARY_COLOR)
    axes[2].set_title("(c) Uncertainty calibration (main)", fontsize=7.5, loc="left", color=TEXT_PRIMARY_COLOR)
    for axis in axes:
        style_axis(axis)
        axis.tick_params(axis="x", labelsize=6.5)
        axis.set_ylim(-0.6, len(PATTERN_NAMES) - 0.3)
    legend_handles = [matplotlib.lines.Line2D([], [], linestyle="none", marker="D" if method_name == "Interpolation" else "o", markersize=4.5, markerfacecolor=SERIES_COLORS[method_name], markeredgecolor="white", label=label) for method_name, label in (("Interpolation", "Interpolation"), ("Big-LaMa, texture", "Big-LaMa (texture)"), ("Fusion (Big-LaMa), L1", "Fusion (Big-LaMa), L1"), (MAIN_METHOD_NAME, "Main: Fusion (Big-LaMa), texture"))]
    figure.legend(handles=legend_handles, loc="upper center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.55, 1.14), handletextpad=0.2, columnspacing=1.2)
    figure.savefig(FIGURES_DIRECTORY_PATH / "pattern_study.pdf", bbox_inches="tight", pad_inches=0.02)
    pyplot.close(figure)


def make_qualitative_figure() -> None:
    file_name = "2020-06-04_15-13-31__0290.gwy16bit.png"
    shown_pattern_names = ["stem_mixed", "regular_rows_keep_every_fourth"]
    ground_truth = load_normalized_image(IMAGES_DIRECTORY_PATH / file_name)
    reconstructions = {name: numpy.load(RESULTS_DIRECTORY_PATH / directory_name / "qualitative_reconstructions.npz") for name, directory_name in (("Interpolation", "interpolation"), ("Big-LaMa (texture)", "big_lama"), ("Main method", "fusion_big_lama"))}
    uncertainties = numpy.load(RESULTS_DIRECTORY_PATH / "fusion_big_lama" / "qualitative_uncertainties.npz")
    crop = (slice(25, 175), slice(30, 255))
    lower_limit, upper_limit = numpy.percentile(ground_truth[crop], [1.0, 99.5])
    column_titles = ["Input (red = skipped)", "Interpolation", "Big-LaMa (texture)", "Main method", "Ground truth", "|error| main", "Uncertainty $\\sigma$ main"]
    figure, axes = pyplot.subplots(2, 7, figsize=(7.1, 1.62), gridspec_kw={"wspace": 0.03, "hspace": 0.04})
    error_colormap = matplotlib.colormaps["magma"].copy()
    error_colormap.set_bad("#d9d9d9")
    for row_index, pattern_name in enumerate(shown_pattern_names):
        key = f"{file_name}|{pattern_name}"
        missing_mask = build_evaluation_mask(file_name, pattern_name, ground_truth.shape)
        main_reconstruction = reconstructions["Main method"][key]
        assert numpy.array_equal(main_reconstruction[~missing_mask], ground_truth[~missing_mask])
        input_display = matplotlib.colormaps["gray"](numpy.clip((ground_truth - lower_limit) / (upper_limit - lower_limit), 0.0, 1.0))
        input_display[missing_mask] = matplotlib.colors.to_rgba("#ec4647")
        error_map = numpy.where(missing_mask, numpy.abs(main_reconstruction - ground_truth), numpy.nan)
        uncertainty_map = numpy.where(missing_mask, uncertainties[key], numpy.nan)
        error_limit = float(numpy.nanpercentile(error_map[crop], 99.0))
        panels = [
            (input_display, {}),
            (reconstructions["Interpolation"][key], {"cmap": "gray", "vmin": lower_limit, "vmax": upper_limit}),
            (reconstructions["Big-LaMa (texture)"][key], {"cmap": "gray", "vmin": lower_limit, "vmax": upper_limit}),
            (main_reconstruction, {"cmap": "gray", "vmin": lower_limit, "vmax": upper_limit}),
            (ground_truth, {"cmap": "gray", "vmin": lower_limit, "vmax": upper_limit}),
            (numpy.ma.masked_invalid(error_map), {"cmap": error_colormap, "vmin": 0.0, "vmax": error_limit}),
            (numpy.ma.masked_invalid(uncertainty_map), {"cmap": error_colormap, "vmin": 0.0, "vmax": error_limit}),
        ]
        for column_index, (panel_image, display_options) in enumerate(panels):
            axis = axes[row_index, column_index]
            axis.imshow(panel_image[crop], interpolation="nearest", **display_options)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row_index == 0:
                axis.set_title(column_titles[column_index], fontsize=6.5, color=TEXT_PRIMARY_COLOR, pad=2)
        axes[row_index, 0].set_ylabel(f"{PATTERN_LABELS[pattern_name]}\n({100 * missing_mask.mean():.0f}% missing)", fontsize=6.5, color=TEXT_PRIMARY_COLOR)
    figure.savefig(FIGURES_DIRECTORY_PATH / "qualitative.pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
    pyplot.close(figure)


SCAN_DIRECTORY_PATH = RESULTS_DIRECTORY_PATH / "scan_prediction"
SCAN_POLICY_LABELS = {"uncertainty": "Adaptive: uncertainty", "change": "Adaptive: change", "regular": "Regular rows", "random": "Random rows"}
SCAN_POLICY_COLORS = {"uncertainty": "#257de0", "change": "#f47230", "regular": "#00b894", "random": NEUTRAL_COLOR}
SCAN_POLICY_MARKERS = {"uncertainty": "o", "change": "^", "regular": "s", "random": "v"}
SCAN_EXAMPLE_SEQUENCE = "sicm_2020_session_2020-06-04"
SCAN_EXAMPLE_FRAME_INDEX = 21
SCAN_SEQUENCE_SHORT_LABELS = {"sicm_two_digit_series": "Two-digit$^\\dagger$", "sicm_2020_session_2020-06-04": "2020-06-04", "sicm_2022_session_2022-04-14": "2022-04-14", "sicm_2022_session_2022-04-20": "2022-04-20"}


def load_scan_table() -> pandas.DataFrame:
    scan_table = pandas.read_csv(SCAN_DIRECTORY_PATH / "validation_scan_metrics_per_frame.csv")
    assert scan_table.groupby(["policy", "scanned_row_fraction"]).size().eq(75).all()
    return scan_table


def make_scan_figure(scan_table: pandas.DataFrame) -> None:
    by_budget = scan_table.groupby(["scanned_row_fraction", "policy"])[["full_PSNR", "full_SSIM"]].mean().unstack()
    budgets = by_budget.index.values * 100
    figure, axes = pyplot.subplots(1, 4, figsize=(7.1, 1.75), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.45], "wspace": 0.62})
    for policy_name in SCAN_POLICY_LABELS:
        for axis, metric_name in ((axes[0], "full_PSNR"), (axes[1], "full_SSIM")):
            axis.plot(budgets, by_budget[metric_name][policy_name].values, color=SCAN_POLICY_COLORS[policy_name], linewidth=1.6, marker=SCAN_POLICY_MARKERS[policy_name], markersize=4.2, markeredgecolor="white", markeredgewidth=0.7, zorder=3)
    axes[0].set_ylabel("whole-frame PSNR (dB)", fontsize=7)
    axes[1].set_ylabel("whole-frame SSIM", fontsize=7)
    axes[0].set_title("(a) Quality vs. rows scanned", fontsize=7.5, loc="left")
    axes[1].set_title("(b) Structure vs. rows scanned", fontsize=7.5, loc="left")
    for axis in axes[:2]:
        axis.set_xticks([25, 50, 75], ["25%", "50%", "75%"])
        axis.set_xlabel("rows scanned", fontsize=7)
        axis.set_xlim(18, 82)
    middle_budget_table = scan_table[scan_table.scanned_row_fraction == 0.5]
    by_sequence = middle_budget_table.groupby(["sequence_identifier", "policy"]).full_PSNR.mean().unstack()
    sequence_order = list(SCAN_SEQUENCE_SHORT_LABELS)
    sequence_positions = numpy.arange(len(sequence_order))[::-1]
    offsets = {"uncertainty": 0.27, "change": 0.09, "regular": -0.09, "random": -0.27}
    for policy_name in SCAN_POLICY_LABELS:
        axes[2].scatter(by_sequence.loc[sequence_order, policy_name].values, sequence_positions + offsets[policy_name], s=17, color=SCAN_POLICY_COLORS[policy_name], marker=SCAN_POLICY_MARKERS[policy_name], edgecolor="white", linewidth=0.6, zorder=3)
    axes[2].set_yticks(sequence_positions, [SCAN_SEQUENCE_SHORT_LABELS[sequence_identifier] for sequence_identifier in sequence_order], fontsize=6.5)
    axes[2].set_ylim(-0.6, len(sequence_order) - 0.4)
    axes[2].set_xlabel("whole-frame PSNR at 50% (dB)", fontsize=7)
    axes[2].set_title("(c) Per held-out sequence", fontsize=7.5, loc="left")
    example_table = middle_budget_table[middle_budget_table.sequence_identifier == SCAN_EXAMPLE_SEQUENCE]
    for policy_name in SCAN_POLICY_LABELS:
        policy_frames = example_table[example_table.policy == policy_name].sort_values("frame_index")
        axes[3].plot(policy_frames.frame_index, policy_frames.full_PSNR, color=SCAN_POLICY_COLORS[policy_name], linewidth=1.1, marker=SCAN_POLICY_MARKERS[policy_name], markersize=2.6, markeredgewidth=0, zorder=3)
    axes[3].axvline(SCAN_EXAMPLE_FRAME_INDEX, color=TEXT_SECONDARY_COLOR, linewidth=0.6, linestyle=":")
    axes[3].text(SCAN_EXAMPLE_FRAME_INDEX + 0.4, axes[3].get_ylim()[0] + 0.3, "Fig. 4", fontsize=6, color=TEXT_SECONDARY_COLOR)
    axes[3].set_xlabel("frame index (frames 0-1 scanned fully)", fontsize=7)
    axes[3].set_ylabel("whole-frame PSNR (dB)", fontsize=7)
    axes[3].set_title("(d) Closed loop, 2020-06-04, 50%", fontsize=7.5, loc="left")
    for axis in axes:
        style_axis(axis)
        axis.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
        axis.tick_params(labelsize=6.5)
    axes[2].grid(axis="y", visible=False)
    legend_handles = [matplotlib.lines.Line2D([], [], color=SCAN_POLICY_COLORS[policy_name], marker=SCAN_POLICY_MARKERS[policy_name], markersize=4.2, markeredgecolor="white", linewidth=1.4, label=label) for policy_name, label in SCAN_POLICY_LABELS.items()]
    figure.legend(handles=legend_handles, loc="upper center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, 1.13), handletextpad=0.3, columnspacing=1.4)
    figure.savefig(FIGURES_DIRECTORY_PATH / "scan_prediction.pdf", bbox_inches="tight", pad_inches=0.02)
    pyplot.close(figure)


def make_scan_example_figure(scan_table: pandas.DataFrame) -> None:
    source_image = numpy.asarray(PIL.Image.open(SCAN_DIRECTORY_PATH / "policies_example_frame.png").convert("RGB"))
    column_boxes = [(10, 428), (445, 863), (879, 1297)]
    row_boxes = {"combined": (47, 326), "uncertainty": (355, 633), "change": (662, 940), "regular": (969, 1248), "random": (1276, 1555)}
    frame_table = scan_table[(scan_table.sequence_identifier == SCAN_EXAMPLE_SEQUENCE) & (scan_table.frame_index == SCAN_EXAMPLE_FRAME_INDEX) & (scan_table.scanned_row_fraction == 0.5)].set_index("policy")
    figure, axes = pyplot.subplots(1, 8, figsize=(7.1, 0.82), gridspec_kw={"wspace": 0.04})
    for policy_index, policy_name in enumerate(SCAN_POLICY_LABELS):
        row_start, row_end = row_boxes[policy_name]
        for panel_index, (column_start, column_end) in enumerate((column_boxes[0], column_boxes[2])):
            axis = axes[2 * policy_index + panel_index]
            axis.imshow(source_image[row_start + 2:row_end - 1, column_start + 2:column_end - 1], interpolation="lanczos")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            axis.set_title("scanned rows" if panel_index == 0 else "|error|", fontsize=5.6, pad=1.2, color=TEXT_SECONDARY_COLOR)
        left_box = axes[2 * policy_index].get_position()
        right_box = axes[2 * policy_index + 1].get_position()
        figure.text((left_box.x0 + right_box.x1) / 2, left_box.y1 + 0.2, f"{SCAN_POLICY_LABELS[policy_name]}: {frame_table.loc[policy_name, 'full_PSNR']:.1f} dB", ha="center", va="bottom", fontsize=6.8, color=TEXT_PRIMARY_COLOR, fontweight="bold" if policy_name == "uncertainty" else "normal")
    figure.savefig(FIGURES_DIRECTORY_PATH / "scan_example.pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
    pyplot.close(figure)


def make_scan_diagnostics_figure(scan_table: pandas.DataFrame) -> None:
    alpha_table = pandas.read_csv(SCAN_DIRECTORY_PATH / "alpha_tuning.csv")
    paired = scan_table.pivot_table(index=["sequence_identifier", "frame_index", "scanned_row_fraction"], columns="policy", values="full_PSNR")
    figure, axes = pyplot.subplots(1, 2, figsize=(3.4, 1.45), gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.55})
    axes[0].plot(alpha_table.alpha, alpha_table.full_PSNR, color=SCAN_POLICY_COLORS["uncertainty"], linewidth=1.5, marker="o", markersize=3.8, markeredgecolor="white", markeredgewidth=0.6)
    axes[0].set_xticks([0.0, 0.5, 1.0], ["0\nchange", "0.5", "1\nuncert."])
    axes[0].set_xlabel(r"$\alpha$", fontsize=7, labelpad=1)
    axes[0].set_ylabel("whole-frame PSNR (dB)", fontsize=6.5)
    axes[0].set_title("(a) Tuning on training seq.", fontsize=7, loc="left")
    budgets = numpy.array([25, 50, 75])
    offsets = {"change": -3.5, "regular": 0.0, "random": 3.5}
    axes[1].axhline(50, color=NEUTRAL_COLOR, linewidth=0.8, linestyle="--")
    for policy_name, offset in offsets.items():
        win_share = (paired["uncertainty"] > paired[policy_name]).groupby(level="scanned_row_fraction").mean().values * 100
        axes[1].scatter(budgets + offset, win_share, s=18, color=SCAN_POLICY_COLORS[policy_name], marker=SCAN_POLICY_MARKERS[policy_name], edgecolor="white", linewidth=0.6, zorder=3, label=f"vs. {SCAN_POLICY_LABELS[policy_name].replace('Adaptive: ', '').lower()}")
    axes[1].set_xticks(budgets, ["25%", "50%", "75%"])
    axes[1].set_xlim(12, 88)
    axes[1].set_ylim(30, 100)
    axes[1].set_xlabel("rows scanned", fontsize=7, labelpad=1)
    axes[1].set_ylabel("frames won (%)", fontsize=6.5)
    axes[1].set_title("(b) Uncertainty planner wins", fontsize=7, loc="left")
    axes[1].legend(fontsize=5.6, frameon=False, loc="lower right", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
    for axis in axes:
        style_axis(axis)
        axis.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
        axis.tick_params(labelsize=6)
    figure.savefig(FIGURES_DIRECTORY_PATH / "scan_diagnostics.pdf", bbox_inches="tight", pad_inches=0.02)
    pyplot.close(figure)


def write_scan_table_and_macros(scan_table: pandas.DataFrame) -> None:
    by_budget = scan_table.groupby(["scanned_row_fraction", "policy"])[["full_PSNR", "full_SSIM"]].mean().unstack()
    policy_order = list(SCAN_POLICY_LABELS)
    lines = []
    for budget in by_budget.index:
        psnr_row = by_budget["full_PSNR"].loc[budget, policy_order]
        ssim_row = by_budget["full_SSIM"].loc[budget, policy_order]
        cells = [f"{bold_if(f'{psnr_row[policy_name]:.2f}', numpy.isclose(psnr_row[policy_name], psnr_row.max()))} / {bold_if(f'{ssim_row[policy_name]:.3f}', numpy.isclose(ssim_row[policy_name], ssim_row.max()))}" for policy_name in policy_order]
        lines.append(f"{100 * budget:.0f}\\% & " + " & ".join(cells) + " \\\\")
    (GENERATED_DIRECTORY_PATH / "table_scan_rows.tex").write_text("\n".join(lines) + "\n")
    paired = scan_table.pivot_table(index=["sequence_identifier", "frame_index", "scanned_row_fraction"], columns="policy", values="full_PSNR")
    win_over_regular = (paired["uncertainty"] > paired["regular"]).groupby(level="scanned_row_fraction").mean()
    psnr_by_budget = by_budget["full_PSNR"]
    alpha_table = pandas.read_csv(SCAN_DIRECTORY_PATH / "alpha_tuning.csv").set_index("alpha")
    by_sequence = scan_table[scan_table.scanned_row_fraction == 0.5].groupby(["sequence_identifier", "policy"]).full_PSNR.mean().unstack()
    macros = {
        "ScanGainTwentyFive": f"{psnr_by_budget.loc[0.25, 'uncertainty'] - psnr_by_budget.loc[0.25, 'regular']:.1f}",
        "ScanGainFifty": f"{psnr_by_budget.loc[0.5, 'uncertainty'] - psnr_by_budget.loc[0.5, 'regular']:.1f}",
        "ScanGainSeventyFive": f"{psnr_by_budget.loc[0.75, 'uncertainty'] - psnr_by_budget.loc[0.75, 'regular']:.1f}",
        "ScanAdaptiveFifty": f"{psnr_by_budget.loc[0.5, 'uncertainty']:.2f}",
        "ScanRegularSeventyFive": f"{psnr_by_budget.loc[0.75, 'regular']:.2f}",
        "ScanAdaptiveTwentyFive": f"{psnr_by_budget.loc[0.25, 'uncertainty']:.2f}",
        "ScanChangeFifty": f"{psnr_by_budget.loc[0.5, 'change']:.2f}",
        "ScanWinRegularFifty": f"{100 * win_over_regular.loc[0.5]:.0f}",
        "ScanWinRegularSeventyFive": f"{100 * win_over_regular.loc[0.75]:.0f}",
        "ScanAlphaZero": f"{alpha_table.loc[0.0, 'full_PSNR']:.2f}",
        "ScanAlphaOne": f"{alpha_table.loc[1.0, 'full_PSNR']:.2f}",
        "ScanUnseenAdaptive": f"{by_sequence.loc['sicm_two_digit_series', 'uncertainty']:.2f}",
        "ScanUnseenCombined": f"{by_sequence.loc['sicm_two_digit_series', 'combined']:.2f}",
        "ScanUnseenRegular": f"{by_sequence.loc['sicm_two_digit_series', 'regular']:.2f}",
        "ScanFramesPerPolicy": f"{int(scan_table.groupby(['policy', 'scanned_row_fraction']).size().iloc[0])}",
    }
    with (GENERATED_DIRECTORY_PATH / "numbers.tex").open("a") as macro_file:
        macro_file.write("".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()))


def compute_missing_fractions(validation_file_names: list[str]) -> dict[str, float]:
    image_shapes = {file_name: load_normalized_image(IMAGES_DIRECTORY_PATH / file_name).shape for file_name in validation_file_names}
    return {pattern_name: float(numpy.mean([build_evaluation_mask(file_name, pattern_name, image_shapes[file_name]).mean() for file_name in validation_file_names])) for pattern_name in PATTERN_NAMES}


def main() -> None:
    FIGURES_DIRECTORY_PATH.mkdir(exist_ok=True)
    GENERATED_DIRECTORY_PATH.mkdir(exist_ok=True)
    pyplot.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix", "pdf.fonttype": 42})
    method_tables = {method_name: load_method_table(directory_name, method_filter) for method_name, (directory_name, method_filter) in METHOD_SOURCES.items()}
    missing_fractions = compute_missing_fractions(sorted(method_tables[MAIN_METHOD_NAME].file_name.unique()))
    write_overall_table(method_tables)
    write_sequence_table(method_tables)
    write_number_macros(method_tables, missing_fractions)
    make_pattern_figure(method_tables)
    make_qualitative_figure()
    scan_table = load_scan_table()
    make_scan_figure(scan_table)
    make_scan_example_figure(scan_table)
    make_scan_diagnostics_figure(scan_table)
    write_scan_table_and_macros(scan_table)
    print({pattern_name: round(fraction, 3) for pattern_name, fraction in missing_fractions.items()})


if __name__ == "__main__":
    main()

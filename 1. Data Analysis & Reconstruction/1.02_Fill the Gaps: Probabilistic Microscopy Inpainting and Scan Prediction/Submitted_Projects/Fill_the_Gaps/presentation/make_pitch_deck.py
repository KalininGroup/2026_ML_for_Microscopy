import pathlib
import sys
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import numpy
import pandas
import scipy.ndimage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

PRESENTATION_DIRECTORY_PATH = pathlib.Path(__file__).resolve().parent
SUBMISSION_DIRECTORY_PATH = PRESENTATION_DIRECTORY_PATH.parent
RESULTS_DIRECTORY_PATH = SUBMISSION_DIRECTORY_PATH / "results"
SCAN_RESULTS_DIRECTORY_PATH = RESULTS_DIRECTORY_PATH / "scan_prediction"
IMAGES_DIRECTORY_PATH = SUBMISSION_DIRECTORY_PATH.parent / "Images"
FIGURES_DIRECTORY_PATH = PRESENTATION_DIRECTORY_PATH / "figures"
DECK_FILE_PATH = PRESENTATION_DIRECTORY_PATH / "fill_the_gaps_pitch.pptx"
sys.path.insert(0, str(SUBMISSION_DIRECTORY_PATH / "starter_kit"))
import scar

GLOBAL_RANDOM_SEED = 2026
EVALUATION_PATTERNS = {
    "random_rows_30_percent": [("random_rows", {"fraction": 0.3})],
    "regular_rows_keep_every_fourth": [("regular_rows", {"interval": 4, "keep_every": True})],
    "pixel_dropouts": list(scar.RECIPES["pixel_dropouts"]),
    "afm_scan": list(scar.RECIPES["afm_scan"]),
    "stem_mixed": list(scar.RECIPES["stem_mixed"]),
}
PATTERN_LABELS = {
    "pixel_dropouts": "Pixel runs",
    "afm_scan": "AFM line scars",
    "stem_mixed": "Large mixed holes",
    "random_rows_30_percent": "Random 30% of rows",
    "regular_rows_keep_every_fourth": "Only every 4th row",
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
L1_FUSION_NAME = "Fusion (Big-LaMa), L1"
BIG_LAMA_TEXTURE_NAME = "Big-LaMa, texture"
SEQUENCE_LABELS = {
    "sicm_two_digit_series": "Two-digit series\n(unseen cell + size)",
    "sicm_2020_session_2020-06-04": "2020-06-04 session",
    "sicm_2022_session_2022-04-14": "2022-04-14 session (8-bit)",
    "sicm_2022_session_2022-04-20": "2022-04-20 session (8-bit)",
}
SCAN_POLICY_STYLES = {
    "uncertainty": ("Uncertainty-driven (ours)", "#257de0", "o", "-"),
    "change": ("Change-driven", "#00b894", "s", "-"),
    "regular": ("Regular rows", "#8c8c8c", "D", "-"),
    "random": ("Random rows", "#8c8c8c", "v", "--"),
}
SCAN_EXAMPLE_SEQUENCE = "sicm_2020_session_2020-06-04"
SCAN_EXAMPLE_FRAME_INDEX = 21
SCAN_EXAMPLE_ROW_FRACTION = 0.5
SCAN_EXAMPLE_PANEL_ROWS = {"uncertainty": 1, "regular": 3}
EXAMPLE_FILE_NAME = "2020-06-04_15-13-31__0290.gwy16bit.png"
EXAMPLE_CROP = (slice(25, 175), slice(30, 255))

MAIN_COLOR = "#257de0"
L1_FUSION_COLOR = "#f47230"
BIG_LAMA_COLOR = "#00b894"
NEUTRAL_COLOR = "#8c8c8c"
MISSING_COLOR = "#ec4647"
TEXT_PRIMARY_COLOR = "#191919"
TEXT_SECONDARY_COLOR = "#666666"
GRID_COLOR = "#e4e4e4"
SLIDE_BACKGROUND_COLOR = "#ffffff"
PANEL_COLOR = "#f3f6fa"
DECK_FONT_NAME = "Arial"
SLIDE_WIDTH_INCHES = 13.333
SLIDE_HEIGHT_INCHES = 7.5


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


def compute_missing_fractions(validation_file_names: list[str]) -> dict[str, float]:
    image_shapes = {file_name: load_normalized_image(IMAGES_DIRECTORY_PATH / file_name).shape for file_name in validation_file_names}
    return {pattern_name: float(numpy.mean([build_evaluation_mask(file_name, pattern_name, image_shapes[file_name]).mean() for file_name in validation_file_names])) for pattern_name in EVALUATION_PATTERNS}


def style_axis(axis: matplotlib.axes.Axes, grid_axis: str = "x") -> None:
    for spine_name in ("top", "right"):
        axis.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        axis.spines[spine_name].set_color(TEXT_SECONDARY_COLOR)
        axis.spines[spine_name].set_linewidth(0.8)
    axis.tick_params(colors=TEXT_SECONDARY_COLOR, labelcolor=TEXT_PRIMARY_COLOR, width=0.8, length=3, labelsize=11)
    axis.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)


def save_figure(figure: matplotlib.figure.Figure, file_name: str) -> pathlib.Path:
    figure_file_path = FIGURES_DIRECTORY_PATH / file_name
    figure.savefig(figure_file_path, dpi=220, bbox_inches="tight", pad_inches=0.04, facecolor=SLIDE_BACKGROUND_COLOR)
    pyplot.close(figure)
    return figure_file_path


def method_color(method_name: str) -> str:
    return {MAIN_METHOD_NAME: MAIN_COLOR, L1_FUSION_NAME: L1_FUSION_COLOR, BIG_LAMA_TEXTURE_NAME: BIG_LAMA_COLOR}.get(method_name, NEUTRAL_COLOR)


def method_label(method_name: str) -> str:
    return "Ours: Fusion (Big-LaMa), texture" if method_name == MAIN_METHOD_NAME else method_name


def make_method_dot_figure(values: pandas.Series, axis_label: str, value_format: str, file_name: str, higher_is_better: bool, figure_size: tuple[float, float]) -> pathlib.Path:
    ordered_values = values.sort_values(ascending=higher_is_better)
    figure, axis = pyplot.subplots(figsize=figure_size)
    positions = numpy.arange(len(ordered_values))
    value_span = ordered_values.max() - ordered_values.min()
    for position, (method_name, value) in zip(positions, ordered_values.items()):
        is_highlighted = method_name in (MAIN_METHOD_NAME, L1_FUSION_NAME, BIG_LAMA_TEXTURE_NAME)
        axis.plot([ordered_values.min() - 0.08 * value_span, value], [position, position], color=GRID_COLOR, linewidth=1.2, zorder=1)
        axis.scatter([value], [position], s=110 if is_highlighted else 70, color=method_color(method_name), edgecolor="white", linewidth=1.5, zorder=3)
        axis.text(value + 0.03 * value_span, position, value_format.format(value), va="center", ha="left", fontsize=11, color=TEXT_PRIMARY_COLOR, fontweight="bold" if method_name == MAIN_METHOD_NAME else "normal")
    axis.set_yticks(positions, [method_label(method_name) for method_name in ordered_values.index])
    for tick_label, method_name in zip(axis.get_yticklabels(), ordered_values.index):
        if method_name == MAIN_METHOD_NAME:
            tick_label.set_fontweight("bold")
    axis.set_xlim(ordered_values.min() - 0.08 * value_span, ordered_values.max() + 0.2 * value_span)
    axis.set_xlabel(axis_label, fontsize=11, color=TEXT_PRIMARY_COLOR)
    style_axis(axis)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    return save_figure(figure, file_name)


def render_grey(image: numpy.ndarray, lower_limit: float, upper_limit: float) -> numpy.ndarray:
    return matplotlib.colormaps["gray"](numpy.clip((image - lower_limit) / (upper_limit - lower_limit), 0.0, 1.0))


def make_reconstruction_strip(pattern_name: str, method_tables: dict[str, pandas.DataFrame], file_name: str) -> pathlib.Path:
    ground_truth = load_normalized_image(IMAGES_DIRECTORY_PATH / EXAMPLE_FILE_NAME)
    missing_mask = build_evaluation_mask(EXAMPLE_FILE_NAME, pattern_name, ground_truth.shape)
    key = f"{EXAMPLE_FILE_NAME}|{pattern_name}"
    interpolation_reconstruction = numpy.load(RESULTS_DIRECTORY_PATH / "interpolation" / "qualitative_reconstructions.npz")[key]
    main_reconstruction = numpy.load(RESULTS_DIRECTORY_PATH / "fusion_big_lama" / "qualitative_reconstructions.npz")[key]
    assert numpy.array_equal(main_reconstruction[~missing_mask], ground_truth[~missing_mask])
    lower_limit, upper_limit = numpy.percentile(ground_truth[EXAMPLE_CROP], [1.0, 99.5])
    pair_psnr = {method_name: float(method_tables[method_name].set_index(["file_name", "pattern_name"]).loc[(EXAMPLE_FILE_NAME, pattern_name), "PSNR"]) for method_name in ("Interpolation", MAIN_METHOD_NAME)}
    input_display = render_grey(ground_truth, lower_limit, upper_limit)
    input_display[missing_mask] = matplotlib.colors.to_rgba(MISSING_COLOR)
    panels = [
        (input_display, f"Scan ({100 * missing_mask.mean():.0f}% skipped, red)", TEXT_PRIMARY_COLOR),
        (render_grey(interpolation_reconstruction, lower_limit, upper_limit), f"Interpolation  {pair_psnr['Interpolation']:.1f} dB", TEXT_PRIMARY_COLOR),
        (render_grey(main_reconstruction, lower_limit, upper_limit), f"Ours  {pair_psnr[MAIN_METHOD_NAME]:.1f} dB", MAIN_COLOR),
        (render_grey(ground_truth, lower_limit, upper_limit), "Ground truth", TEXT_PRIMARY_COLOR),
    ]
    figure, axes = pyplot.subplots(1, 4, figsize=(11.0, 2.75), gridspec_kw={"wspace": 0.04})
    for axis, (panel_image, panel_title, title_color) in zip(axes, panels):
        axis.imshow(panel_image[EXAMPLE_CROP], interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_title(panel_title, fontsize=12, color=title_color, fontweight="bold" if title_color == MAIN_COLOR else "normal", pad=4)
    return save_figure(figure, file_name)


def make_hero_figure() -> pathlib.Path:
    pattern_name = "stem_mixed"
    ground_truth = load_normalized_image(IMAGES_DIRECTORY_PATH / EXAMPLE_FILE_NAME)
    missing_mask = build_evaluation_mask(EXAMPLE_FILE_NAME, pattern_name, ground_truth.shape)
    key = f"{EXAMPLE_FILE_NAME}|{pattern_name}"
    main_reconstruction = numpy.load(RESULTS_DIRECTORY_PATH / "fusion_big_lama" / "qualitative_reconstructions.npz")[key]
    uncertainty = numpy.load(RESULTS_DIRECTORY_PATH / "fusion_big_lama" / "qualitative_uncertainties.npz")[key]
    lower_limit, upper_limit = numpy.percentile(ground_truth[EXAMPLE_CROP], [1.0, 99.5])
    input_display = render_grey(ground_truth, lower_limit, upper_limit)
    input_display[missing_mask] = matplotlib.colors.to_rgba(MISSING_COLOR)
    uncertainty_colormap = matplotlib.colormaps["magma"].copy()
    uncertainty_colormap.set_bad("#d9d9d9")
    uncertainty_map = numpy.ma.masked_invalid(numpy.where(missing_mask, uncertainty, numpy.nan))
    figure, axes = pyplot.subplots(1, 3, figsize=(11.0, 2.75), gridspec_kw={"wspace": 0.04})
    panels = [
        (input_display, {}, "Damaged scan"),
        (render_grey(main_reconstruction, lower_limit, upper_limit), {}, "Our reconstruction"),
        (uncertainty_map, {"cmap": uncertainty_colormap, "vmin": 0.0, "vmax": float(numpy.nanpercentile(uncertainty_map.filled(numpy.nan)[EXAMPLE_CROP], 99.0))}, "Our confidence map (bright = unsure)"),
    ]
    for axis, (panel_image, display_options, panel_title) in zip(axes, panels):
        axis.imshow(panel_image[EXAMPLE_CROP], interpolation="nearest", **display_options)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_title(panel_title, fontsize=12, color=TEXT_PRIMARY_COLOR, pad=4)
    return save_figure(figure, "hero.png")


def make_error_uncertainty_figure() -> pathlib.Path:
    ground_truth = load_normalized_image(IMAGES_DIRECTORY_PATH / EXAMPLE_FILE_NAME)
    shown_pattern_names = ["stem_mixed", "regular_rows_keep_every_fourth"]
    reconstructions = numpy.load(RESULTS_DIRECTORY_PATH / "fusion_big_lama" / "qualitative_reconstructions.npz")
    uncertainties = numpy.load(RESULTS_DIRECTORY_PATH / "fusion_big_lama" / "qualitative_uncertainties.npz")
    colormap = matplotlib.colormaps["magma"].copy()
    colormap.set_bad("#d9d9d9")
    figure, axes = pyplot.subplots(2, 2, figsize=(5.6, 4.1), gridspec_kw={"wspace": 0.04, "hspace": 0.1})
    for row_index, pattern_name in enumerate(shown_pattern_names):
        key = f"{EXAMPLE_FILE_NAME}|{pattern_name}"
        missing_mask = build_evaluation_mask(EXAMPLE_FILE_NAME, pattern_name, ground_truth.shape)
        error_map = numpy.where(missing_mask, numpy.abs(reconstructions[key] - ground_truth), numpy.nan)
        uncertainty_map = numpy.where(missing_mask, uncertainties[key], numpy.nan)
        error_limit = float(numpy.nanpercentile(error_map[EXAMPLE_CROP], 99.0))
        uncertainty_limit = float(numpy.nanpercentile(uncertainty_map[EXAMPLE_CROP], 99.0))
        for column_index, (panel_map, panel_limit) in enumerate(((error_map, error_limit), (uncertainty_map, uncertainty_limit))):
            axis = axes[row_index, column_index]
            axis.imshow(numpy.ma.masked_invalid(panel_map)[EXAMPLE_CROP], cmap=colormap, vmin=0.0, vmax=panel_limit, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[row_index, 0].set_ylabel(PATTERN_LABELS[pattern_name], fontsize=11, color=TEXT_PRIMARY_COLOR)
    axes[0, 0].set_title("Actual error", fontsize=12, color=TEXT_PRIMARY_COLOR, pad=4)
    axes[0, 1].set_title("Predicted uncertainty", fontsize=12, color=TEXT_PRIMARY_COLOR, pad=4)
    return save_figure(figure, "error_vs_uncertainty.png")


def make_coverage_figure(main_table: pandas.DataFrame, missing_fractions: dict[str, float]) -> pathlib.Path:
    pattern_names = sorted(EVALUATION_PATTERNS, key=lambda pattern_name: missing_fractions[pattern_name])
    coverage_by_pattern = main_table.groupby("pattern_name").coverage_90.mean().loc[pattern_names]
    coverage_by_pattern_and_sequence = main_table.groupby(["pattern_name", "sequence_identifier"]).coverage_90.mean().unstack()
    positions = numpy.arange(len(pattern_names))[::-1]
    figure, axis = pyplot.subplots(figsize=(4.7, 4.6))
    axis.axvline(0.9, color=TEXT_SECONDARY_COLOR, linewidth=1.0, linestyle="--", zorder=1)
    axis.text(0.903, positions.max() + 0.55, "ideal 0.90", fontsize=10.5, color=TEXT_SECONDARY_COLOR, ha="left")
    for position, pattern_name in zip(positions, pattern_names):
        sequence_values = coverage_by_pattern_and_sequence.loc[pattern_name]
        axis.plot([sequence_values.min(), sequence_values.max()], [position, position], color=MAIN_COLOR, alpha=0.3, linewidth=6, solid_capstyle="round", zorder=2)
        axis.scatter([coverage_by_pattern[pattern_name]], [position], s=110, color=MAIN_COLOR, edgecolor="white", linewidth=1.5, zorder=3)
        axis.text(sequence_values.max() + 0.006, position, f"{coverage_by_pattern[pattern_name]:.2f}", va="center", fontsize=11, color=TEXT_PRIMARY_COLOR)
    axis.set_yticks(positions, [f"{PATTERN_LABELS[pattern_name]} ({100 * missing_fractions[pattern_name]:.0f}%)" for pattern_name in pattern_names])
    axis.set_xlim(coverage_by_pattern_and_sequence.values.min() - 0.01, coverage_by_pattern_and_sequence.values.max() + 0.04)
    axis.set_ylim(-0.6, len(pattern_names) - 0.1)
    axis.set_xlabel("coverage_90: share of errors in the 90% band\ndot = all pairs, bar = range over\nthe 4 held-out sequences", fontsize=10.5, color=TEXT_PRIMARY_COLOR)
    style_axis(axis)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    return save_figure(figure, "coverage_by_pattern.png")


def make_generalisation_figure(method_tables: dict[str, pandas.DataFrame]) -> pathlib.Path:
    sequence_identifiers = list(SEQUENCE_LABELS)
    positions = numpy.arange(len(sequence_identifiers))[::-1]
    interpolation_psnr = method_tables["Interpolation"].groupby("sequence_identifier").PSNR.mean().loc[sequence_identifiers]
    main_table = method_tables[MAIN_METHOD_NAME]
    main_psnr = main_table.groupby("sequence_identifier").PSNR.mean().loc[sequence_identifiers]
    main_coverage = main_table.groupby("sequence_identifier").coverage_90.mean().loc[sequence_identifiers]
    image_counts = main_table.groupby("sequence_identifier").file_name.nunique().loc[sequence_identifiers]
    figure, axes = pyplot.subplots(1, 2, figsize=(10.6, 3.5), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.08})
    for position, sequence_identifier in zip(positions, sequence_identifiers):
        axes[0].plot([interpolation_psnr[sequence_identifier], main_psnr[sequence_identifier]], [position, position], color=GRID_COLOR, linewidth=3, zorder=1)
        axes[0].scatter([interpolation_psnr[sequence_identifier]], [position], s=90, marker="D", color=NEUTRAL_COLOR, edgecolor="white", linewidth=1.5, zorder=3)
        axes[0].scatter([main_psnr[sequence_identifier]], [position], s=110, color=MAIN_COLOR, edgecolor="white", linewidth=1.5, zorder=3)
        axes[0].text(main_psnr[sequence_identifier] + 0.25, position, f"{main_psnr[sequence_identifier]:.1f} dB (+{main_psnr[sequence_identifier] - interpolation_psnr[sequence_identifier]:.1f})", va="center", fontsize=11, color=TEXT_PRIMARY_COLOR)
        axes[1].scatter([main_coverage[sequence_identifier]], [position], s=110, color=MAIN_COLOR, edgecolor="white", linewidth=1.5, zorder=3)
        axes[1].text(main_coverage[sequence_identifier] + 0.009, position, f"{main_coverage[sequence_identifier]:.2f}", va="center", fontsize=11, color=TEXT_PRIMARY_COLOR)
    axes[0].set_yticks(positions, [f"{SEQUENCE_LABELS[sequence_identifier]}, {image_counts[sequence_identifier]} frames" for sequence_identifier in sequence_identifiers])
    axes[0].set_xlim(min(interpolation_psnr.min(), main_psnr.min()) - 0.4, main_psnr.max() + 1.6)
    axes[0].set_xlabel("PSNR on skipped pixels (dB)", fontsize=11, color=TEXT_PRIMARY_COLOR)
    axes[0].set_title("Accuracy per unseen sequence", fontsize=12, color=TEXT_PRIMARY_COLOR, loc="left")
    axes[0].legend(handles=[matplotlib.lines.Line2D([], [], linestyle="none", marker="D", markersize=8, markerfacecolor=NEUTRAL_COLOR, markeredgecolor="white", label="Interpolation"), matplotlib.lines.Line2D([], [], linestyle="none", marker="o", markersize=9, markerfacecolor=MAIN_COLOR, markeredgecolor="white", label="Ours")], loc="lower right", frameon=False, fontsize=10.5)
    axes[1].axvline(0.9, color=TEXT_SECONDARY_COLOR, linewidth=1.0, linestyle="--", zorder=1)
    axes[1].set_xlim(0.8, 1.0)
    axes[1].set_yticks(positions, [])
    axes[1].set_xlabel("coverage_90 (ideal 0.90, dashed)", fontsize=11, color=TEXT_PRIMARY_COLOR)
    axes[1].set_title("Calibration per unseen sequence", fontsize=12, color=TEXT_PRIMARY_COLOR, loc="left")
    for axis in axes:
        style_axis(axis)
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.set_ylim(-0.6, len(sequence_identifiers) - 0.4)
    return save_figure(figure, "generalisation_by_sequence.png")


def find_texture_window(ground_truth: numpy.ndarray, missing_mask: numpy.ndarray, window_size: int) -> tuple[slice, slice]:
    gradient_magnitude = numpy.hypot(*numpy.gradient(ground_truth.astype(numpy.float64)))
    score_map = scipy.ndimage.uniform_filter(missing_mask.astype(numpy.float64), window_size) * scipy.ndimage.uniform_filter(gradient_magnitude, window_size)
    half_window = window_size // 2
    valid_scores = numpy.full(score_map.shape, -numpy.inf)
    valid_scores[half_window : ground_truth.shape[0] - half_window, half_window : ground_truth.shape[1] - half_window] = score_map[half_window : ground_truth.shape[0] - half_window, half_window : ground_truth.shape[1] - half_window]
    center_row, center_column = numpy.unravel_index(numpy.argmax(valid_scores), valid_scores.shape)
    return slice(center_row - half_window, center_row + half_window), slice(center_column - half_window, center_column + half_window)


def make_texture_zoom_figure() -> pathlib.Path:
    pattern_name = "stem_mixed"
    ground_truth = load_normalized_image(IMAGES_DIRECTORY_PATH / EXAMPLE_FILE_NAME)
    missing_mask = build_evaluation_mask(EXAMPLE_FILE_NAME, pattern_name, ground_truth.shape)
    key = f"{EXAMPLE_FILE_NAME}|{pattern_name}"
    window = find_texture_window(ground_truth, missing_mask, 56)
    lower_limit, upper_limit = numpy.percentile(ground_truth[window], [1.0, 99.5])
    input_display = render_grey(ground_truth, lower_limit, upper_limit)
    input_display[missing_mask] = matplotlib.colors.to_rgba(MISSING_COLOR)
    panels = [
        (input_display, "Scan (red = skipped)", TEXT_PRIMARY_COLOR),
        (render_grey(numpy.load(RESULTS_DIRECTORY_PATH / "interpolation" / "qualitative_reconstructions.npz")[key], lower_limit, upper_limit), "Interpolation", TEXT_PRIMARY_COLOR),
        (render_grey(numpy.load(RESULTS_DIRECTORY_PATH / "fusion_big_lama" / "qualitative_reconstructions.npz")[key], lower_limit, upper_limit), "Ours", MAIN_COLOR),
        (render_grey(ground_truth, lower_limit, upper_limit), "Ground truth", TEXT_PRIMARY_COLOR),
    ]
    figure, axes = pyplot.subplots(1, 4, figsize=(8.4, 2.35), gridspec_kw={"wspace": 0.05})
    for axis, (panel_image, panel_title, title_color) in zip(axes, panels):
        axis.imshow(panel_image[window], interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_title(panel_title, fontsize=12, color=title_color, fontweight="bold" if title_color == MAIN_COLOR else "normal", pad=4)
    return save_figure(figure, "texture_zoom.png")


def make_pattern_figure(method_tables: dict[str, pandas.DataFrame], missing_fractions: dict[str, float]) -> pathlib.Path:
    pattern_names = sorted(EVALUATION_PATTERNS, key=lambda pattern_name: missing_fractions[pattern_name])
    shown_method_names = ["Interpolation", BIG_LAMA_TEXTURE_NAME, L1_FUSION_NAME, MAIN_METHOD_NAME]
    offsets = dict(zip(shown_method_names, [0.27, 0.09, -0.09, -0.27]))
    positions = numpy.arange(len(pattern_names))[::-1]
    psnr_by_pattern = pandas.DataFrame({method_name: method_tables[method_name].groupby("pattern_name").PSNR.mean().loc[pattern_names] for method_name in shown_method_names})
    figure, axis = pyplot.subplots(figsize=(7.4, 4.3))
    for position, pattern_name in zip(positions, pattern_names):
        axis.plot([psnr_by_pattern.loc[pattern_name].min(), psnr_by_pattern.loc[pattern_name].max()], [position, position], color=GRID_COLOR, linewidth=3, zorder=1)
        best_method_name = psnr_by_pattern.loc[pattern_name].idxmax()
        axis.text(psnr_by_pattern.loc[pattern_name].max() + 0.25, position, f"best {psnr_by_pattern.loc[pattern_name, best_method_name]:.1f} dB", va="center", fontsize=10.5, color=TEXT_PRIMARY_COLOR)
    for method_name in shown_method_names:
        axis.scatter(psnr_by_pattern[method_name].values, positions + offsets[method_name], s=95, marker="D" if method_name == "Interpolation" else "o", color=method_color(method_name), edgecolor="white", linewidth=1.3, zorder=3, label=method_label(method_name).replace("Big-LaMa, texture", "Big-LaMa alone (texture)"))
    axis.set_yticks(positions, [f"{PATTERN_LABELS[pattern_name]}\n{100 * missing_fractions[pattern_name]:.0f}% skipped" for pattern_name in pattern_names])
    axis.set_xlim(psnr_by_pattern.values.min() - 0.5, psnr_by_pattern.values.max() + 2.2)
    axis.set_xlabel("PSNR on skipped pixels (dB)", fontsize=11, color=TEXT_PRIMARY_COLOR)
    axis.legend(loc="upper center", bbox_to_anchor=(0.45, 1.17), ncol=2, frameon=False, fontsize=10.5, handletextpad=0.2, columnspacing=1.2)
    style_axis(axis)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.set_ylim(-0.6, len(pattern_names) - 0.4)
    return save_figure(figure, "psnr_by_pattern.png")


def make_scan_budget_figure(scan_table: pandas.DataFrame) -> pathlib.Path:
    psnr_by_budget = scan_table.groupby(["policy", "scanned_row_fraction"]).full_PSNR.mean().unstack("policy")
    figure, axis = pyplot.subplots(figsize=(5.0, 4.4))
    budgets = psnr_by_budget.index.to_numpy()
    label_positions = {}
    for policy_name, (policy_label, policy_color, policy_marker, policy_line_style) in SCAN_POLICY_STYLES.items():
        values = psnr_by_budget[policy_name].to_numpy()
        is_ours = policy_name == "uncertainty"
        axis.plot(100 * budgets, values, color=policy_color, linestyle=policy_line_style, linewidth=2.6 if is_ours else 1.8, zorder=3 if is_ours else 2)
        axis.scatter(100 * budgets, values, s=80 if is_ours else 55, marker=policy_marker, color=policy_color, edgecolor="white", linewidth=1.3, zorder=4)
        label_positions[policy_name] = values[-1]
    label_offsets = {"uncertainty": 0.0, "change": 0.0, "regular": 0.9, "random": -0.9}
    for policy_name, (policy_label, policy_color, policy_marker, policy_line_style) in SCAN_POLICY_STYLES.items():
        axis.text(100 * budgets[-1] + 2.5, label_positions[policy_name] + label_offsets[policy_name], f"{policy_label}\n{label_positions[policy_name]:.1f} dB", va="center", fontsize=10.5, color=TEXT_PRIMARY_COLOR, fontweight="bold" if policy_name == "uncertainty" else "normal")
    regular_values = psnr_by_budget["regular"].to_numpy()
    ours_middle = psnr_by_budget.loc[0.5, "uncertainty"]
    equivalent_regular_percent = 100 * numpy.interp(ours_middle, regular_values, budgets)
    axis.annotate("", xy=(equivalent_regular_percent, ours_middle), xytext=(50, ours_middle), arrowprops={"arrowstyle": "->", "color": TEXT_SECONDARY_COLOR, "linewidth": 1.2, "linestyle": "--"}, zorder=1)
    axis.plot([equivalent_regular_percent, equivalent_regular_percent], [psnr_by_budget.values.min() - 1, ours_middle], color=TEXT_SECONDARY_COLOR, linewidth=0.9, linestyle=":", zorder=1)
    axis.text(equivalent_regular_percent + 1, psnr_by_budget.values.min() - 0.6, f"regular rows need\n{equivalent_regular_percent:.0f}% for our 50%", fontsize=9.5, color=TEXT_SECONDARY_COLOR, va="bottom")
    axis.set_ylim(psnr_by_budget.values.min() - 1, psnr_by_budget.values.max() + 1)
    axis.set_xticks(100 * budgets, [f"{100 * budget:.0f}%" for budget in budgets])
    axis.set_xlim(100 * budgets[0] - 4, 100 * budgets[-1] + 4)
    axis.set_xlabel("rows scanned per frame", fontsize=11, color=TEXT_PRIMARY_COLOR)
    axis.set_ylabel("whole-frame PSNR (dB)", fontsize=11, color=TEXT_PRIMARY_COLOR)
    style_axis(axis, grid_axis="y")
    return save_figure(figure, "scan_budget_curve.png")


def crop_scan_example_panels() -> dict[tuple[str, int], numpy.ndarray]:
    figure_image = numpy.asarray(matplotlib.image.imread(SCAN_RESULTS_DIRECTORY_PATH / "policies_example_frame.png"))[..., :3]
    non_white_pixels = figure_image.min(axis=2) < 235 / 255
    row_is_panel = non_white_pixels.mean(axis=1) > 0.5
    row_edges = numpy.flatnonzero(numpy.diff(row_is_panel.astype(int))) + 1
    row_bands = list(zip(row_edges[0::2], row_edges[1::2]))
    assert len(row_bands) == len(SCAN_POLICY_STYLES) + 1, row_bands
    first_band = non_white_pixels[row_bands[0][0] : row_bands[0][1]]
    column_is_panel = first_band.mean(axis=0) > 0.5
    column_edges = numpy.flatnonzero(numpy.diff(column_is_panel.astype(int))) + 1
    column_bands = list(zip(column_edges[0::2], column_edges[1::2]))
    assert len(column_bands) == 3, column_bands
    return {(policy_name, column_index): figure_image[row_bands[band_index][0] : row_bands[band_index][1], column_bands[column_index][0] : column_bands[column_index][1]] for policy_name, band_index in SCAN_EXAMPLE_PANEL_ROWS.items() for column_index in range(3)}


def make_scan_example_figure(scan_table: pandas.DataFrame) -> pathlib.Path:
    panels = crop_scan_example_panels()
    example_rows = scan_table[(scan_table.sequence_identifier == SCAN_EXAMPLE_SEQUENCE) & (scan_table.frame_index == SCAN_EXAMPLE_FRAME_INDEX) & (scan_table.scanned_row_fraction == SCAN_EXAMPLE_ROW_FRACTION)].set_index("policy")
    figure, axes = pyplot.subplots(2, 2, figsize=(5.4, 4.3), gridspec_kw={"wspace": 0.04, "hspace": 0.16})
    for row_index, policy_name in enumerate(SCAN_EXAMPLE_PANEL_ROWS):
        for column_position, column_index in enumerate((0, 2)):
            axis = axes[row_index, column_position]
            axis.imshow(panels[(policy_name, column_index)], interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        policy_label = SCAN_POLICY_STYLES[policy_name][0].replace(" (ours)", "")
        label_color = MAIN_COLOR if policy_name == "uncertainty" else TEXT_PRIMARY_COLOR
        axes[row_index, 0].set_ylabel(f"{policy_label}\n{example_rows.loc[policy_name, 'full_PSNR']:.1f} dB", fontsize=11, color=label_color, fontweight="bold" if policy_name == "uncertainty" else "normal")
    axes[0, 0].set_title("Scanned rows (red = skipped)", fontsize=11, color=TEXT_PRIMARY_COLOR, pad=4)
    axes[0, 1].set_title("Absolute error", fontsize=11, color=TEXT_PRIMARY_COLOR, pad=4)
    figure.suptitle("Example frame, 50% of rows, whole-frame PSNR", fontsize=10.5, color=TEXT_SECONDARY_COLOR, y=0.995)
    return save_figure(figure, "scan_example_frame.png")


def hex_to_rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color.lstrip("#").upper())


def add_text_box(slide: object, left: float, top: float, width: float, height: float, paragraphs: list[tuple[str, float, str, bool]], alignment: PP_ALIGN = PP_ALIGN.LEFT, vertical_anchor: MSO_ANCHOR = MSO_ANCHOR.TOP) -> object:
    text_box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    text_frame = text_box.text_frame
    text_frame.word_wrap = True
    text_frame.vertical_anchor = vertical_anchor
    for margin_name in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(text_frame, margin_name, Inches(0.02))
    for paragraph_index, (text, font_size, color, is_bold) in enumerate(paragraphs):
        paragraph = text_frame.paragraphs[0] if paragraph_index == 0 else text_frame.add_paragraph()
        paragraph.alignment = alignment
        paragraph.space_after = Pt(font_size * 0.25)
        run = paragraph.add_run()
        run.text = text
        run.font.name = DECK_FONT_NAME
        run.font.size = Pt(font_size)
        run.font.bold = is_bold
        run.font.color.rgb = hex_to_rgb(color)
    return text_box


def add_rectangle(slide: object, left: float, top: float, width: float, height: float, fill_color: str, shape_type: MSO_SHAPE = MSO_SHAPE.RECTANGLE) -> object:
    rectangle = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    rectangle.fill.solid()
    rectangle.fill.fore_color.rgb = hex_to_rgb(fill_color)
    rectangle.line.fill.background()
    rectangle.shadow.inherit = False
    return rectangle


def add_picture_fitted(slide: object, image_file_path: pathlib.Path, left: float, top: float, maximum_width: float, maximum_height: float) -> object:
    picture = slide.shapes.add_picture(str(image_file_path), Inches(left), Inches(top))
    scale = min(Inches(maximum_width) / picture.width, Inches(maximum_height) / picture.height)
    picture.width = int(picture.width * scale)
    picture.height = int(picture.height * scale)
    picture.left = int(Inches(left) + (Inches(maximum_width) - picture.width) / 2)
    picture.top = int(Inches(top) + (Inches(maximum_height) - picture.height) / 2)
    return picture


VERDICT_STYLES = {
    "good": ("#0aac23", "#ffffff", "✓"),
    "warning": ("#fbb315", "#0b0b0b", "!"),
    "critical": ("#dc3c3d", "#ffffff", "✕"),
}


def add_badge(slide: object, left: float, top: float, label: str, fill_color: str, text_color: str, fixed_width: float | None = None) -> float:
    badge_width = fixed_width if fixed_width is not None else 0.45 + 0.115 * len(label)
    badge = add_rectangle(slide, left, top, badge_width, 0.36, fill_color, MSO_SHAPE.ROUNDED_RECTANGLE)
    badge.text_frame.margin_left = badge.text_frame.margin_right = Inches(0.08)
    badge.text_frame.margin_top = badge.text_frame.margin_bottom = Inches(0.0)
    badge.text_frame.word_wrap = False
    badge_paragraph = badge.text_frame.paragraphs[0]
    badge_paragraph.alignment = PP_ALIGN.CENTER
    badge_run = badge_paragraph.add_run()
    badge_run.text = label.upper()
    badge_run.font.name = DECK_FONT_NAME
    badge_run.font.size = Pt(12)
    badge_run.font.bold = True
    badge_run.font.color.rgb = hex_to_rgb(text_color)
    return badge_width


def add_verdict_badge(slide: object, left: float, top: float, verdict_text: str, verdict_tier: str, fixed_width: float | None = None) -> float:
    fill_color, text_color, icon = VERDICT_STYLES[verdict_tier]
    return add_badge(slide, left, top, f"{icon} {verdict_text}", fill_color, text_color, fixed_width)


def add_slide_header(slide: object, criterion_label: str, headline: str, slide_number: int, slide_count: int, seconds_label: str, verdict: tuple[str, str] | None = None) -> None:
    add_rectangle(slide, 0.0, 0.0, SLIDE_WIDTH_INCHES, 0.09, MAIN_COLOR)
    chip_width = add_badge(slide, 0.55, 0.38, criterion_label, MAIN_COLOR, "#ffffff")
    if verdict is not None:
        add_verdict_badge(slide, 0.55 + chip_width + 0.15, 0.38, verdict[0], verdict[1])
    add_text_box(slide, 0.55, 0.82, 12.2, 0.9, [(headline, 28, TEXT_PRIMARY_COLOR, True)])
    add_text_box(slide, 10.8, 7.08, 2.0, 0.3, [(f"{slide_number}/{slide_count}  ·  {seconds_label}", 10, TEXT_SECONDARY_COLOR, False)], alignment=PP_ALIGN.RIGHT)
    add_text_box(slide, 0.55, 7.08, 9.0, 0.3, [("Fill the Gaps · Challenge 1.2 · 83 held-out images × 5 fixed masks, official evaluate.py on skipped pixels only", 10, TEXT_SECONDARY_COLOR, False)])


def add_stat_column(slide: object, left: float, top: float, width: float, statistics: list[tuple[str, str, bool]]) -> None:
    card_height = 1.42
    for statistic_index, (value_text, caption_text, is_limitation) in enumerate(statistics):
        card_top = top + statistic_index * (card_height + 0.18)
        add_rectangle(slide, left, card_top, width, card_height, PANEL_COLOR, MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
        add_rectangle(slide, left, card_top + 0.18, 0.07, card_height - 0.36, VERDICT_STYLES["warning"][0] if is_limitation else MAIN_COLOR)
        add_text_box(slide, left + 0.28, card_top + 0.12, width - 0.4, 0.62, [(value_text, 30, TEXT_PRIMARY_COLOR if is_limitation else MAIN_COLOR, True)])
        add_text_box(slide, left + 0.28, card_top + 0.74, width - 0.4, 0.62, [(caption_text, 12.5, TEXT_PRIMARY_COLOR, False)])


def set_speaker_notes(slide: object, notes_text: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes_text


def add_pipeline_box(slide: object, left: float, top: float, width: float, height: float, title: str, body: str, fill_color: str, text_color: str) -> None:
    box = add_rectangle(slide, left, top, width, height, fill_color, MSO_SHAPE.ROUNDED_RECTANGLE)
    box.adjustments[0] = 0.12
    add_text_box(slide, left + 0.15, top + 0.12, width - 0.3, height - 0.24, [(title, 16, text_color, True), (body, 12.5, text_color, False)], vertical_anchor=MSO_ANCHOR.MIDDLE)


def add_arrow(slide: object, begin_left: float, begin_top: float, end_left: float, end_top: float) -> None:
    connector = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(begin_left), Inches(begin_top), Inches(end_left), Inches(end_top))
    connector.line.color.rgb = hex_to_rgb(TEXT_SECONDARY_COLOR)
    connector.line.width = Pt(2)
    line_element = connector.line._get_or_add_ln()
    tail_end = line_element.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle", "w": "med", "len": "med"})
    line_element.append(tail_end)


def build_deck(figure_paths: dict[str, pathlib.Path], numbers: dict[str, str]) -> None:
    presentation = Presentation()
    presentation.slide_width = Inches(SLIDE_WIDTH_INCHES)
    presentation.slide_height = Inches(SLIDE_HEIGHT_INCHES)
    blank_layout = presentation.slide_layouts[6]
    slide_count = 9

    slide = presentation.slides.add_slide(blank_layout)
    add_rectangle(slide, 0.0, 0.0, SLIDE_WIDTH_INCHES, 0.09, MAIN_COLOR)
    add_text_box(slide, 0.55, 0.45, 12.2, 0.4, [("CHALLENGE 1.2 · PROBABILISTIC MICROSCOPY INPAINTING AND SCAN PREDICTION", 13, MAIN_COLOR, True)])
    add_text_box(slide, 0.55, 0.8, 12.2, 0.8, [("Fill the Gaps", 40, TEXT_PRIMARY_COLOR, True)])
    add_text_box(slide, 0.55, 1.5, 12.2, 0.6, [("Scan less, reconstruct faithfully, know when to trust it", 24, TEXT_PRIMARY_COLOR, False)])
    add_text_box(slide, 0.55, 2.1, 12.2, 0.5, [("Scanning probe microscopes are slow. We skip scan lines, fill them with a learned model, return a calibrated confidence map for every filled pixel, and use it to choose which lines to skip in the next frame. Measured pixels are never changed.", 15, TEXT_SECONDARY_COLOR, False)])
    add_picture_fitted(slide, figure_paths["hero"], 0.55, 2.95, 12.2, 2.9)
    hero_statistics = [(f"{numbers['l1_psnr_short']} dB", "on skipped pixels of unseen cells, best of 9 methods"), (f"{numbers['main_coverage_percent']}%", "of true errors inside our 90% band (ideal 90%)"), (f"{numbers['scan_fewer_lines']}% fewer", "scan lines for the same quality (next-frame planning)")]
    for statistic_index, (value_text, caption_text) in enumerate(hero_statistics):
        add_text_box(slide, 0.55 + statistic_index * 4.1, 5.95, 3.9, 0.6, [(value_text, 30, MAIN_COLOR, True)])
        add_text_box(slide, 0.55 + statistic_index * 4.1, 6.55, 3.9, 0.4, [(caption_text, 13, TEXT_PRIMARY_COLOR, False)])
    add_text_box(slide, 10.8, 7.08, 2.0, 0.3, [(f"1/{slide_count}  ·  8 s", 10, TEXT_SECONDARY_COLOR, False)], alignment=PP_ALIGN.RIGHT)
    set_speaker_notes(slide, "[0:00-0:08] Scanning microscopes are slow. We skip scan lines, fill them in, and say how much to trust every filled pixel.")

    slide = presentation.slides.add_slide(blank_layout)
    add_slide_header(slide, "Method", "Two experts fused per pixel: interpolation + fine-tuned Big-LaMa", 2, slide_count, "12 s")
    add_pipeline_box(slide, 0.55, 2.55, 2.3, 1.7, "Damaged scan", "skipped lines, runs, holes (official scar.py masks)", PANEL_COLOR, TEXT_PRIMARY_COLOR)
    add_pipeline_box(slide, 3.45, 1.85, 3.1, 1.35, "Directional interpolation", "row + column, near-exact on thin gaps", PANEL_COLOR, TEXT_PRIMARY_COLOR)
    add_pipeline_box(slide, 3.45, 3.55, 3.1, 1.45, "Big-LaMa, fine-tuned", "pretrained Fourier-conv. inpainter, + gradient & power-spectrum loss for real texture", PANEL_COLOR, TEXT_PRIMARY_COLOR)
    add_pipeline_box(slide, 7.15, 2.4, 2.6, 2.0, "Fusion network", "21k params: per-pixel weight between the two + small correction", MAIN_COLOR, "#ffffff")
    add_pipeline_box(slide, 10.35, 1.85, 2.45, 1.35, "Reconstruction", "measured pixels copied back unchanged", PANEL_COLOR, TEXT_PRIMARY_COLOR)
    add_pipeline_box(slide, 10.35, 3.55, 2.45, 1.45, "Confidence map", "reruns hiding 10% of measured pixels, calibrated scale", PANEL_COLOR, TEXT_PRIMARY_COLOR)
    add_arrow(slide, 2.85, 3.3, 3.45, 2.55)
    add_arrow(slide, 2.85, 3.5, 3.45, 4.25)
    add_arrow(slide, 6.55, 2.55, 7.15, 3.2)
    add_arrow(slide, 6.55, 4.25, 7.15, 3.6)
    add_arrow(slide, 9.75, 3.2, 10.35, 2.55)
    add_arrow(slide, 9.75, 3.6, 10.35, 4.25)
    add_text_box(slide, 0.55, 5.45, 12.2, 1.4, [
        ("Honest protocol", 15, TEXT_PRIMARY_COLOR, True),
        ("589 SICM images of living cells · split by sequence, frozen and fingerprinted · 4 held-out sequences never trained on · separate fixed masks for model selection, calibration and reporting · 9 methods compared with the same official metrics", 13.5, TEXT_SECONDARY_COLOR, False),
    ])
    set_speaker_notes(slide, "[0:08-0:20] Interpolation handles thin gaps, a fine-tuned Big-LaMa fills large holes, and a tiny network fuses them per pixel. Calibrated reruns give the confidence map. Measured pixels are never changed.")

    slide = presentation.slides.add_slide(blank_layout)
    add_slide_header(slide, "#1 Accuracy on masked pixels", f"{numbers['l1_psnr_short']} dB on the skipped pixels, best of 9 methods", 3, slide_count, "15 s", ("Strongest result", "good"))
    add_picture_fitted(slide, figure_paths["accuracy"], 0.45, 1.65, 6.4, 3.0)
    add_picture_fitted(slide, figure_paths["strip"], 0.45, 4.7, 8.6, 2.25)
    add_stat_column(slide, 9.35, 1.7, 3.45, [
        (f"{numbers['l1_psnr_short']} dB", f"Fusion (Big-LaMa), SSIM {numbers['l1_ssim']}: best on every accuracy metric", False),
        (f"{numbers['big_lama_l1_psnr']} dB", "fine-tuned Big-LaMa alone, second best", False),
        (f"+{numbers['main_gain_mixed']} dB", "over interpolation on large holes", False),
    ])
    add_text_box(slide, 6.95, 1.75, 2.3, 2.6, [("Dots: mean PSNR on the skipped pixels of 415 held-out image–mask pairs (official evaluate.py).", 11.5, TEXT_SECONDARY_COLOR, False), ("Orange = fusion trained with L1, blue = with texture loss.", 11.5, TEXT_SECONDARY_COLOR, False)])
    set_speaker_notes(slide, f"[0:20-0:35] Accuracy is our strongest result. On unseen images and five skipping patterns, scored by the official script, our fusion reaches {numbers['l1_psnr_short']} dB, best of nine methods, and {numbers['main_gain_mixed']} dB above interpolation on large holes.")

    slide = presentation.slides.add_slide(blank_layout)
    add_slide_header(slide, "#2 Uncertainty calibration", f"{numbers['main_coverage_percent']}% of true errors fall inside the predicted 90% band", 4, slide_count, "15 s", ("Strong · one weak spot", "good"))
    add_picture_fitted(slide, figure_paths["error_uncertainty"], 0.45, 1.7, 4.6, 5.25)
    add_picture_fitted(slide, figure_paths["coverage"], 5.1, 1.7, 4.1, 5.25)
    add_stat_column(slide, 9.35, 1.7, 3.45, [
        (numbers["main_coverage"], "coverage_90 (ideal 0.90); scales fitted on separate calibration masks", False),
        (f"{numbers['big_lama_uncertainty_pearson']}–{numbers['main_uncertainty_pearson']}", f"uncertainty–error correlation; a perfect map reaches only ≈ {numbers['pearson_ceiling']}", False),
        (numbers["coverage_weak_spot"], "Limit: coverage of regular rows on 2020-06-04 (fewest lines)", True),
    ])
    set_speaker_notes(slide, f"[0:35-0:50] Calibration is strong: {numbers['main_coverage_percent']} percent of true errors fall inside our 90 percent band. Uncertainty tracks error at {numbers['main_uncertainty_pearson']}; a perfect map reaches about {numbers['pearson_ceiling']}. Weak spot: regular rows on one sequence, {numbers['coverage_weak_spot_percent']} percent.")

    slide = presentation.slides.add_slide(blank_layout)
    add_slide_header(slide, "#3 Generalisation to unseen data", "Gains and calibration hold on every unseen sequence", 5, slide_count, "12 s", ("Good · small test set", "good"))
    add_picture_fitted(slide, figure_paths["generalisation"], 0.45, 1.75, 8.75, 4.2)
    add_text_box(slide, 0.55, 6.05, 8.6, 0.9, [("Whole held-out sequences: unseen cells, an unseen image size (256×256) and the 8-bit 2022 data. Split by sequence, never by frame; each sequence's uncertainty scale is fitted on the other three.", 12.5, TEXT_SECONDARY_COLOR, False)])
    add_stat_column(slide, 9.35, 1.7, 3.45, [
        ("4 / 4", "unseen sequences where we beat interpolation", False),
        (f"{numbers['coverage_sequence_minimum']}–{numbers['coverage_sequence_maximum']}", "coverage_90 range across unseen sequences", False),
        ("4 sequences", "Limit: SICM only, no external test set", True),
    ])
    set_speaker_notes(slide, "[0:50-1:02] Every number comes from whole held-out sequences: unseen cells, a new image size, 8-bit data. We beat interpolation on all four. Limit: only four SICM sequences.")

    slide = presentation.slides.add_slide(blank_layout)
    add_slide_header(slide, "#4 Next-frame scan prediction", f"Uncertainty picks the lines: same quality, {numbers['scan_fewer_lines']}% fewer lines", 6, slide_count, "18 s", ("Works from 50% of rows", "warning"))
    add_picture_fitted(slide, figure_paths["scan_budget"], 0.45, 1.65, 4.55, 4.35)
    add_picture_fitted(slide, figure_paths["scan_example"], 5.05, 1.65, 4.2, 4.35)
    add_text_box(slide, 0.55, 6.08, 8.6, 0.9, [(f"Closed loop on the 4 held-out sequences, {numbers['scan_frame_count']} planned frames per policy and budget, each plan from the policy's own previous reconstructions. Row weight α tuned on training data: uncertainty alone beat frame-to-frame change. Regular rows keep a higher SSIM at 25–50%.", 11.5, TEXT_SECONDARY_COLOR, False)])
    add_stat_column(slide, 9.35, 1.7, 3.45, [
        (f"+{numbers['scan_gain_middle']} dB", f"vs regular rows at 50% of rows (+{numbers['scan_gain_high']} dB at 75%)", False),
        (f"{numbers['scan_equivalent_percent']}%", f"of rows regular skipping needs to match our 50%: {numbers['scan_fewer_lines']}% fewer lines", False),
        (f"+{numbers['scan_gain_low']} dB", f"Limit: no clear gain at 25%; swings {numbers['scan_swing_ours']} vs {numbers['scan_swing_regular']} dB between frames", True),
    ])
    set_speaker_notes(slide, f"[1:02-1:20] For the next frame, our uncertainty picks which lines to measure. At half the rows it beats regular skipping by {numbers['scan_gain_middle']} dB, the quality regular skipping needs {numbers['scan_equivalent_percent']} percent of rows for. Below half, no clear gain, and quality swings more between frames.")

    slide = presentation.slides.add_slide(blank_layout)
    add_slide_header(slide, "#5 Skipping pattern & amount", f"Every 4th line scanned still gives {numbers['l1_every_fourth']} dB", 7, slide_count, "11 s", ("Covered · no full sweep", "warning"))
    add_picture_fitted(slide, figure_paths["patterns"], 0.45, 1.65, 8.75, 5.3)
    add_stat_column(slide, 9.35, 1.7, 3.45, [
        (f"{numbers['l1_every_fourth']} dB", f"75% of rows skipped (4× faster); interpolation {numbers['interpolation_every_fourth']} dB", False),
        (f"+{numbers['main_gain_mixed']} dB", "learned model gains most where holes are large", False),
        ("1 amount", "Limit: one skip amount per pattern; amounts swept only for whole rows (25/50/75%)", True),
    ])
    set_speaker_notes(slide, f"[1:20-1:31] Five skipping patterns, 9 to 75 percent missing: thin gaps are easy, large holes need learning. Every fourth line still gives {numbers['l1_every_fourth']} dB. No per-pattern sweep of the amount.")

    slide = presentation.slides.add_slide(blank_layout)
    add_slide_header(slide, "#6 Physical plausibility", "Texture loss gives more realistic spectra, at a cost", 8, slide_count, "13 s", ("Partial · trade-off", "warning"))
    add_picture_fitted(slide, figure_paths["spectrum"], 0.45, 1.65, 8.75, 2.95)
    add_picture_fitted(slide, figure_paths["texture"], 0.45, 4.7, 8.75, 2.15)
    add_stat_column(slide, 9.35, 1.7, 3.45, [
        (f"−{numbers['big_lama_texture_reduction']}%", f"spectrum error, Big-LaMa {numbers['big_lama_l1_spectrum']} → {numbers['big_lama_spectrum']}; fusion −{numbers['spectrum_reduction']}%", False),
        (f"−{numbers['big_lama_texture_psnr_cost']} dB", f"Limit: PSNR cost for Big-LaMa (fusion −{numbers['texture_psnr_cost']} dB)", True),
        ("1 answer", f"Limit: no sampled alternatives; faint stripes on every-4th-row scans (spectrum error {numbers['main_spectrum_every_fourth']})", True),
    ])
    set_speaker_notes(slide, f"[1:31-1:44] Plausibility is partial. Texture loss cuts spectrum error by {numbers['big_lama_texture_reduction']} percent, but costs up to {numbers['big_lama_texture_psnr_cost']} dB, and we return one answer, not samples.")

    slide = presentation.slides.add_slide(blank_layout)
    add_rectangle(slide, 0.0, 0.0, SLIDE_WIDTH_INCHES, 0.09, MAIN_COLOR)
    add_text_box(slide, 0.55, 0.45, 12.2, 0.8, [("Scorecard against the challenge criteria", 30, TEXT_PRIMARY_COLOR, True)])
    scorecard_rows = [
        ("1", "Accuracy on masked pixels", f"{numbers['l1_psnr_short']} dB, best of 9 methods", ("Strongest result", "good")),
        ("2", "Uncertainty calibration", f"{numbers['main_coverage_percent']}% of errors in 90% band; weak spot {numbers['coverage_weak_spot']}", ("Strong · one weak spot", "good")),
        ("3", "Generalisation to unseen data", "4/4 held-out sequences; only 4, SICM only", ("Good · small test set", "good")),
        ("4", "Next-frame line prediction", f"+{numbers['scan_gain_middle']} dB at 50%, {numbers['scan_fewer_lines']}% fewer lines; none at 25%", ("Works from 50% of rows", "warning")),
        ("5", "Skipping pattern & amount", "5 patterns + 25/50/75% rows; no per-pattern sweep", ("Covered · no full sweep", "warning")),
        ("6", "Physical plausibility (SPM texture)", f"−{numbers['big_lama_texture_reduction']}% spectrum error for ≤{numbers['big_lama_texture_psnr_cost']} dB; one answer", ("Partial · trade-off", "warning")),
        ("7", "STEM lattice preservation", "no STEM data available: not built or tested", ("Not addressed", "critical")),
    ]
    row_height = 0.66
    table_top = 1.45
    for row_index, (rank_text, criterion_text, evidence_text, verdict) in enumerate(scorecard_rows):
        row_top = table_top + row_index * row_height
        if row_index % 2 == 0:
            add_rectangle(slide, 0.55, row_top, 12.25, row_height, PANEL_COLOR)
        add_text_box(slide, 0.7, row_top + 0.13, 0.5, 0.42, [(rank_text, 20, MAIN_COLOR, True)])
        add_text_box(slide, 1.25, row_top + 0.16, 3.9, 0.42, [(criterion_text, 15, TEXT_PRIMARY_COLOR, True)])
        add_text_box(slide, 5.0, row_top + 0.17, 4.65, 0.42, [(evidence_text, 13, TEXT_SECONDARY_COLOR, False)])
        add_verdict_badge(slide, 9.75, row_top + 0.15, verdict[0], verdict[1], 3.0)
    add_text_box(slide, 0.55, table_top + 7 * row_height + 0.2, 12.2, 0.8, [("Accuracy, calibration and generalisation are our strongest results; line prediction works from half the rows up; texture is an open trade-off; STEM was not possible without data.", 14, TEXT_PRIMARY_COLOR, False)])
    add_text_box(slide, 10.8, 7.08, 2.0, 0.3, [(f"9/{slide_count}  ·  16 s", 10, TEXT_SECONDARY_COLOR, False)], alignment=PP_ALIGN.RIGHT)
    set_speaker_notes(slide, "[1:44-2:00] In short: accuracy, calibration and generalisation are our strongest results. Line prediction works from half the rows up. Texture is an open trade-off, and without STEM data we could not test lattice preservation. Thank you.")

    presentation.save(DECK_FILE_PATH)


def main() -> None:
    FIGURES_DIRECTORY_PATH.mkdir(exist_ok=True)
    pyplot.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "axes.titleweight": "normal"})
    method_tables = {method_name: load_method_table(directory_name, method_filter) for method_name, (directory_name, method_filter) in METHOD_SOURCES.items()}
    main_table = method_tables[MAIN_METHOD_NAME]
    missing_fractions = compute_missing_fractions(sorted(main_table.file_name.unique()))
    mean_metrics = pandas.DataFrame({method_name: table.reindex(columns=["PSNR", "SSIM", "Pearson", "MSE", "MAE", "spectrum_error", "distribution_distance"]).mean() for method_name, table in method_tables.items()}).T
    psnr_by_pattern = pandas.DataFrame({method_name: table.groupby("pattern_name").PSNR.mean() for method_name, table in method_tables.items()})
    coverage_by_sequence = main_table.groupby("sequence_identifier").coverage_90.mean()
    psnr_gain_by_sequence = main_table.groupby("sequence_identifier").PSNR.mean() - method_tables["Interpolation"].groupby("sequence_identifier").PSNR.mean()
    assert (psnr_gain_by_sequence > 0).all()
    assert mean_metrics.PSNR.idxmax() == L1_FUSION_NAME and mean_metrics.SSIM.idxmax() == L1_FUSION_NAME and mean_metrics.Pearson.idxmax() == L1_FUSION_NAME
    assert mean_metrics.distribution_distance.idxmin() == L1_FUSION_NAME and mean_metrics.MSE.idxmin() == L1_FUSION_NAME and mean_metrics.MAE.idxmin() == L1_FUSION_NAME
    assert psnr_by_pattern.loc["regular_rows_keep_every_fourth"].idxmax() == L1_FUSION_NAME
    scan_table = pandas.read_csv(SCAN_RESULTS_DIRECTORY_PATH / "validation_scan_metrics_per_frame.csv")
    scan_psnr_by_budget = scan_table.groupby(["scanned_row_fraction", "policy"]).full_PSNR.mean().unstack("policy")
    scan_ssim_by_budget = scan_table.groupby(["scanned_row_fraction", "policy"]).full_SSIM.mean().unstack("policy")
    scan_frame_counts = scan_table.groupby(["policy", "scanned_row_fraction"]).size()
    alpha_tuning = pandas.read_csv(SCAN_RESULTS_DIRECTORY_PATH / "alpha_tuning.csv")
    selected_alpha = float(alpha_tuning.loc[alpha_tuning.full_PSNR.idxmax(), "alpha"])
    assert selected_alpha == 1.0 and (scan_table[scan_table.policy == "combined"].alpha == 1.0).all()
    assert scan_frame_counts.nunique() == 1
    assert (scan_psnr_by_budget["uncertainty"] > scan_psnr_by_budget[["change", "regular", "random"]].max(axis=1)).all()
    assert list(scan_psnr_by_budget.index) == [0.25, 0.5, 0.75]
    scan_table_sorted = scan_table.sort_values(["policy", "scanned_row_fraction", "sequence_identifier", "frame_index"])
    frame_swing = scan_table_sorted.groupby(["policy", "scanned_row_fraction", "sequence_identifier"]).full_PSNR.diff().abs().groupby([scan_table_sorted.policy, scan_table_sorted.scanned_row_fraction]).mean()
    win_share = pandas.read_csv(SCAN_RESULTS_DIRECTORY_PATH / "combined_win_share.csv").set_index("scanned_row_fraction")
    regular_by_budget = scan_psnr_by_budget["regular"]
    equivalent_regular_fraction = float(numpy.interp(scan_psnr_by_budget.loc[0.5, "uncertainty"], regular_by_budget.to_numpy(), regular_by_budget.index.to_numpy()))
    big_lama_table = method_tables[BIG_LAMA_TEXTURE_NAME]
    coverage_by_pattern_and_sequence = main_table.groupby(["pattern_name", "sequence_identifier"]).coverage_90.mean()
    assert coverage_by_pattern_and_sequence.idxmin() == ("regular_rows_keep_every_fourth", "sicm_2020_session_2020-06-04")
    main_spectrum_by_pattern = main_table.groupby("pattern_name").spectrum_error.mean()
    assert main_spectrum_by_pattern.idxmax() == "regular_rows_keep_every_fourth"
    assert win_share.loc[0.25, "combined beats regular"] < 0.6
    numbers = {
        "scan_equivalent_percent": f"{100 * equivalent_regular_fraction:.0f}",
        "scan_fewer_lines": f"{100 * (1 - 0.5 / equivalent_regular_fraction):.0f}",
        "scan_gain_low": f"{scan_psnr_by_budget.loc[0.25, 'uncertainty'] - scan_psnr_by_budget.loc[0.25, 'regular']:.1f}",
        "scan_swing_ours": f"{frame_swing.loc[('uncertainty', 0.5)]:.1f}",
        "scan_swing_regular": f"{frame_swing.loc[('regular', 0.5)]:.1f}",
        "coverage_weak_spot": f"{coverage_by_pattern_and_sequence.min():.2f}",
        "coverage_weak_spot_percent": f"{100 * coverage_by_pattern_and_sequence.min():.0f}",
        "big_lama_uncertainty_pearson": f"{big_lama_table.uncertainty_vs_error_Pearson.mean():.2f}",
        "pearson_ceiling": f"{numpy.sqrt(2 / numpy.pi):.1f}",
        "l1_psnr_short": f"{mean_metrics.loc[L1_FUSION_NAME, 'PSNR']:.1f}",
        "big_lama_l1_psnr": f"{mean_metrics.loc['Big-LaMa, L1', 'PSNR']:.1f}",
        "big_lama_l1_spectrum": f"{mean_metrics.loc['Big-LaMa, L1', 'spectrum_error']:.3f}",
        "big_lama_texture_reduction": f"{100 * (1 - mean_metrics.loc[BIG_LAMA_TEXTURE_NAME, 'spectrum_error'] / mean_metrics.loc['Big-LaMa, L1', 'spectrum_error']):.0f}",
        "big_lama_texture_psnr_cost": f"{mean_metrics.loc['Big-LaMa, L1', 'PSNR'] - mean_metrics.loc[BIG_LAMA_TEXTURE_NAME, 'PSNR']:.2f}",
        "main_spectrum_every_fourth": f"{main_spectrum_by_pattern['regular_rows_keep_every_fourth']:.2f}",
        "scan_alpha": f"{selected_alpha:.0f}",
        "scan_frame_count": f"{scan_frame_counts.iloc[0]}",
        "scan_gain_middle": f"{scan_psnr_by_budget.loc[0.5, 'uncertainty'] - scan_psnr_by_budget.loc[0.5, 'regular']:.1f}",
        "scan_gain_high": f"{scan_psnr_by_budget.loc[0.75, 'uncertainty'] - scan_psnr_by_budget.loc[0.75, 'regular']:.1f}",
        "scan_uncertainty_middle": f"{scan_psnr_by_budget.loc[0.5, 'uncertainty']:.1f}",
        "scan_regular_middle": f"{scan_psnr_by_budget.loc[0.5, 'regular']:.1f}",
        "scan_uncertainty_ssim_low": f"{scan_ssim_by_budget.loc[0.25, 'uncertainty']:.3f}",
        "scan_regular_ssim_low": f"{scan_ssim_by_budget.loc[0.25, 'regular']:.3f}",
        "main_psnr": f"{mean_metrics.loc[MAIN_METHOD_NAME, 'PSNR']:.2f}",
        "l1_psnr": f"{mean_metrics.loc[L1_FUSION_NAME, 'PSNR']:.2f}",
        "l1_ssim": f"{mean_metrics.loc[L1_FUSION_NAME, 'SSIM']:.3f}",
        "l1_pearson": f"{mean_metrics.loc[L1_FUSION_NAME, 'Pearson']:.3f}",
        "l1_distribution_distance": f"{mean_metrics.loc[L1_FUSION_NAME, 'distribution_distance']:.4f}",
        "interpolation_psnr": f"{mean_metrics.loc['Interpolation', 'PSNR']:.2f}",
        "main_gain_mixed": f"{psnr_by_pattern.loc['stem_mixed', MAIN_METHOD_NAME] - psnr_by_pattern.loc['stem_mixed', 'Interpolation']:.1f}",
        "l1_every_fourth": f"{psnr_by_pattern.loc['regular_rows_keep_every_fourth', L1_FUSION_NAME]:.1f}",
        "interpolation_every_fourth": f"{psnr_by_pattern.loc['regular_rows_keep_every_fourth', 'Interpolation']:.1f}",
        "main_coverage": f"{main_table.coverage_90.mean():.3f}",
        "main_coverage_percent": f"{100 * main_table.coverage_90.mean():.0f}",
        "main_uncertainty_pearson": f"{main_table.uncertainty_vs_error_Pearson.mean():.2f}",
        "main_sample_mean_psnr": f"{main_table.sample_mean_PSNR.mean():.2f}",
        "coverage_sequence_minimum": f"{coverage_by_sequence.min():.2f}",
        "coverage_sequence_maximum": f"{coverage_by_sequence.max():.2f}",
        "big_lama_spectrum": f"{mean_metrics.loc[BIG_LAMA_TEXTURE_NAME, 'spectrum_error']:.3f}",
        "big_lama_spectrum_reduction": f"{100 * (1 - mean_metrics.loc[BIG_LAMA_TEXTURE_NAME, 'spectrum_error'] / mean_metrics.loc['Interpolation', 'spectrum_error']):.0f}",
        "spectrum_reduction": f"{100 * (1 - mean_metrics.loc[MAIN_METHOD_NAME, 'spectrum_error'] / mean_metrics.loc[L1_FUSION_NAME, 'spectrum_error']):.0f}",
        "texture_psnr_cost": f"{mean_metrics.loc[L1_FUSION_NAME, 'PSNR'] - mean_metrics.loc[MAIN_METHOD_NAME, 'PSNR']:.2f}",
    }
    figure_paths = {
        "hero": make_hero_figure(),
        "accuracy": make_method_dot_figure(mean_metrics.PSNR, "mean PSNR on skipped pixels (dB, higher is better)", "{:.2f}", "psnr_by_method.png", True, (6.6, 3.3)),
        "strip": make_reconstruction_strip("stem_mixed", method_tables, "reconstruction_strip.png"),
        "error_uncertainty": make_error_uncertainty_figure(),
        "coverage": make_coverage_figure(main_table, missing_fractions),
        "generalisation": make_generalisation_figure(method_tables),
        "spectrum": make_method_dot_figure(mean_metrics.spectrum_error.dropna(), "mean spectrum error on skipped pixels (lower = more realistic texture)", "{:.3f}", "spectrum_error_by_method.png", False, (8.6, 2.9)),
        "texture": make_texture_zoom_figure(),
        "patterns": make_pattern_figure(method_tables, missing_fractions),
        "scan_budget": make_scan_budget_figure(scan_table),
        "scan_example": make_scan_example_figure(scan_table),
    }
    build_deck(figure_paths, numbers)
    print(numbers)
    print(DECK_FILE_PATH)


if __name__ == "__main__":
    main()

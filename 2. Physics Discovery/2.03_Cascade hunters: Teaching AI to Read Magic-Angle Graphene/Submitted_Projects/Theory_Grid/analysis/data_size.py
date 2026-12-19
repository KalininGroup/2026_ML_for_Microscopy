import json
from pathlib import Path

import matplotlib.pyplot as plt

ANALYSIS_FOLDER = Path(__file__).parent
TABLE_COLUMNS = ["score", "exact_easy", "exact_medium", "exact_hard", "train_nll", "nll"]


def main() -> None:
    reports = load_final_reports()
    for map_count, report in reports.items():
        values = "  ".join(f"{column} {report[column]:.4f}" for column in TABLE_COLUMNS)
        print(f"{map_count:>9,} {values}")
    draw_figure(reports)


def load_final_reports() -> dict[int, dict[str, float]]:
    reports = {}
    for run_folder in Path("runs").glob("maps-*"):
        map_count = int(run_folder.name.removeprefix("maps-"))
        last_line = (run_folder / "metrics.jsonl").read_text().splitlines()[-1]
        reports[map_count] = json.loads(last_line)
    return dict(sorted(reports.items()))


def draw_figure(reports: dict[int, dict[str, float]]) -> None:
    plt.style.use(ANALYSIS_FOLDER / "figures.mplstyle")
    figure, axis = plt.subplots(figsize=(5.5, 3.6))
    draw_curve(axis, reports, "nll", label="fresh maps", label_side="bottom")
    draw_curve(axis, reports, "train_nll", label="training maps", label_side="top")
    axis.set(xlabel="distinct training maps", ylabel="−log probability of the truth")
    axis.set_title("Beyond 30,000 maps, more data no longer helps")
    figure.savefig(ANALYSIS_FOLDER / "figures" / "data_size.png")


def draw_curve(
    axis: plt.Axes, reports: dict[int, dict[str, float]], metric: str, label: str, label_side: str
) -> None:
    map_counts = list(reports)
    values = [report[metric] for report in reports.values()]
    axis.loglog(map_counts, values, "o-", markersize=7)
    axis.text(map_counts[1] * 1.4, values[1], label, va=label_side)


if __name__ == "__main__":
    main()

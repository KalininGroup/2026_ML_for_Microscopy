"""Build an offline AFM scan report from a single programme or the original two-run example."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPLAY = HERE / "replay"
CORE = REPLAY / "software"
sys.path.insert(0, str(CORE))

# The archived solver sets numerical thread limits before importing NumPy.
import twin
import numpy as np


def check_replay() -> None:
    """Check every entry before using the original code, inputs or figures for a report."""
    twin.verify(REPLAY, "MANIFEST.sha256")
    twin.verify(CORE, "inputs.sha256")


def plot_record(folder: Path, pair: bool) -> str:
    """Require the figures and the loaded data to be from the same run."""
    manifest = "pair.sha256" if pair else "numeric.sha256"
    record = twin.stamp(folder / "numeric" / manifest)
    plots = folder / "plots"
    listed = twin.verify(plots, "plots.sha256")
    expected = {"height-maps.png", "height-components.png", "plot_source.json"}
    expected |= {"response-A.png", "response-B.png", "compare.png"} if pair else {"response-custom.png"}
    if not expected <= listed:
        raise ValueError("The report requires a complete set of plots.")
    source = json.loads((plots / "plot_source.json").read_bytes())
    if source != {"numeric_record": record, "code": twin.stamp(CORE / "plots.py")}:
        raise ValueError("These plots do not match the numerical record and plotting source.")
    return record


def compact(run: tuple, tag: str) -> dict:
    """A row-indexed display copy. Never use this display to produce the numerical scores."""
    _, maps, metrics, setup = run
    keys = {
        "t": "time_s", "x": "x_nm", "y": "y_nm", "dx": "dx_nm", "dy": "dy_nm",
        "z": "vertical_effect_nm", "lat": "lateral_effect_nm",
        "ref": "reference_nm", "scan": "distorted_nm",
    }
    shape = maps["time_s"].shape
    if len(shape) != 2 or any(maps[key].shape != shape for key in keys.values()):
        raise ValueError("The spatial arrays must all share one raster grid.")
    if not all(np.isfinite(maps[key]).all() for key in keys.values()):
        raise ValueError("An image or trajectory sample is missing.")
    # A single consistent frame origin and square pixels are enforced by the source reader.
    if not (np.all(maps["x_nm"] == maps["x_nm"][0]) and
            np.all(maps["y_nm"] == maps["y_nm"][:, :1])):
        raise ValueError("Nominal XY positions must be on the regular input grid.")
    out = {
        "tag": tag, "hold": metrics["hold_duration_s"], "pitch": setup["pitch_nm"],
        "sensors": setup["sensors"], "rows": shape[0], "cols": shape[1],
        "minX": float(min(maps["x_nm"].min(), (maps["x_nm"] + maps["dx_nm"]).min())),
        "maxX": float(max(maps["x_nm"].max(), (maps["x_nm"] + maps["dx_nm"]).max())),
        "minY": float(min(maps["y_nm"].min(), (maps["y_nm"] + maps["dy_nm"]).min())),
        "maxY": float(max(maps["y_nm"].max(), (maps["y_nm"] + maps["dy_nm"]).max())),
    }
    for name, key in keys.items():
        data = maps[key]
        if name == "x":
            data = data[0]
        if name == "y":
            data = data[:, 0]
        out[name] = data.tolist()
    return out


def overview(tag: str, run: tuple, prefix: str, pair: bool) -> str:
    _, _, m, _ = run
    path = prefix + "numeric/" + (tag + "/" if pair else "")
    title = f"Run {tag}" if pair else "Input"
    return (
        f'<tr><th scope="row">{title}</th>'
        f'<td>{m["hold_duration_s"]} s</td>'
        f'<td>{m["xyz_rms_nm"]:.3f}</td><td>{m["peak_xyz_nm"]:.3f}</td>'
        f'<td>{m["lateral_height_rms_nm"]:.3f}</td><td>{m["vertical_height_rms_nm"]:.3f}</td>'
        f'<td><strong>{m["height_rms_nm"]:.3f}</strong></td>'
        f'<td><a href="{path}trajectory.csv">Pixels</a> · <a href="{path}response.csv">Traces</a> · '
        f'<a href="{path}metrics.json">Metrics</a> · <a href="{path}checks.json">Checks</a></td></tr>'
    )


def review(folder: Path, page: Path) -> None:
    """Render a local report without a new forward solve. Only accept this package's own layouts."""
    if page.exists() or page.is_symlink():
        raise FileExistsError("Choose an unused HTML file or output directory.")
    if folder == REPLAY and page.parent.resolve() == HERE:
        prefix = "replay/"
    elif folder == page.parent:
        prefix = ""
    else:
        raise ValueError("Keep the report with its local numerical and plot directories.")
    data = folder / "numeric"
    pair = (data / "pair.sha256").is_file()
    if pair:
        twin.verify(data, "pair.sha256")
        runs = {tag: twin.result(data / tag) for tag in ("A", "B")}
        expected = twin.compare(runs["A"], runs["B"])
        saved = json.loads((data / "comparison.json").read_bytes())
        if (saved.keys() != expected.keys() or
                any(saved[k] != expected[k] for k in ("first", "reserved", "shared_prefix_pixels")) or
                any(abs(saved[k] - expected[k]) > 1e-9 for k in
                    ("shared_trace_max_abs_in_native_units", "shared_prefix_max_abs_nm", "raster_change_rms_nm")) or
                any(abs(value - saved["B_minus_A"][key]) > 1e-9
                    for key, value in expected["B_minus_A"].items())):
            raise ValueError("The pair comparison is inconsistent with the pixel data.")
    else:
        runs = {"custom": twin.result(data)}
    record = plot_record(folder, pair)
    payload = [compact(run, tag) for tag, run in runs.items()]
    overview_rows = "".join(overview(tag, run, prefix, pair) for tag, run in runs.items())
    figure_titles = {
        "height-maps": "Reference, timed scan and signed height error",
        "height-components": "Lateral resampling and vertical offset",
    }
    if pair:
        figure_titles["compare"] = "How changing the hold affects X, Y and Z"
    for tag in runs:
        label = "Run " + tag if pair else "Input"
        figure_titles["response-" + tag] = f"{label} · Thermal state, sensors and displacement"
    figures = "".join(
        f'<figure><a href="{prefix}plots/{key}.png"><img src="{prefix}plots/{key}.png" '
        f'alt="{name}" loading="lazy"></a><figcaption>{name} · '
        f'<a href="{prefix}plots/{key}.svg">Vector figure</a></figcaption></figure>'
        for key, name in figure_titles.items()
    )
    if pair:
        message = (
            "The same 10 K rise, surface and pixel times. Run B delays cooling by 48 seconds. "
            "The first 1,658 positions agree. Compare later rows to see why a shared peak "
            "displacement can still give different images."
        )
    else:
        message = (
            "Your supplied heater programme drives a fixed, hypothetical mount. Compare the nominal "
            "line with the path sampled during the scan. Virtual sensors report the model's response."
        )
    replacements = {
        "STORY": message,
        "SUMMARY": overview_rows,
        "FIGURES": figures,
        "RECORD": record,
        "DATA": json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"),
    }
    template = (HERE / "review.template.html").read_text(encoding="utf-8")
    for key, value in replacements.items():
        token = "@@" + key + "@@"
        if template.count(token) != 1:
            raise ValueError("The review template has an invalid placeholder.")
        template = template.replace(token, value)
    with page.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(template)


def create(args: argparse.Namespace) -> None:
    """Run in a fresh directory. Write the completion manifest only after all stages pass."""
    dest = twin.safe_output(args.out)
    if dest.is_relative_to(REPLAY):
        raise ValueError("Keep new work outside the archived replay.")
    if args.mode == "scan" and len(set(args.sensors)) != len(args.sensors):
        raise ValueError("Choose distinct sensors.")
    dest.mkdir(mode=0o700)
    numeric = dest / "numeric"
    if args.mode == "demo":
        twin.demo(numeric)
    else:
        twin.simulate(numeric, args.programme, args.surface, args.raster, args.pitch_nm, args.sensors)
    twin.render(numeric, dest / "plots")
    review(dest, dest / "review.html")
    provenance = {
        "launcher_sha256": twin.stamp(HERE / "run.py"),
        "template_sha256": twin.stamp(HERE / "review.template.html"),
        "replay_manifest_sha256": twin.stamp(REPLAY / "MANIFEST.sha256"),
        "command": args.mode,
        "model": "Synthetic forward dynamics only. No correction, landmark, or hardware.",
    }
    twin.write(dest / "report-source.json", provenance)
    numeric_manifest = "numeric/pair.sha256" if args.mode == "demo" else "numeric/numeric.sha256"
    twin.manifest(dest, "COMPLETE.sha256", [numeric_manifest, "plots/plots.sha256", "review.html", "report-source.json"])
    twin.verify(dest, "COMPLETE.sha256")
    print("Completed. Open review.html in the new folder.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    demo = modes.add_parser("demo", help="Recompute the original paired example and plots in a fresh folder.")
    scan = modes.add_parser("scan", help="Run a single editable programme on a compatible surface and raster.")
    report = modes.add_parser("review", help="Rebuild only the archived review next to this script. No new solve.")
    for option in (demo, scan):
        option.add_argument("--out", type=Path, required=True, help="Fresh output folder with existing parent.")
    scan.add_argument("--programme", type=Path, required=True, help="CSV columns time_s,stage_rise_K.")
    scan.add_argument("--surface", type=Path, default=twin.INPUT / "surface.npy", help="Reference heights, nm (NPY).")
    scan.add_argument("--raster", type=Path, default=twin.INPUT / "raster.csv", help="Timed pixel CSV.")
    scan.add_argument("--pitch-nm", type=float, default=16.0, help="Common square pixel spacing (default 16 nm).")
    scan.add_argument("--sensors", choices=tuple(twin.CORNERS), nargs="+", default=list(twin.CORNERS))
    report.add_argument("--name", default="review-regenerated.html", help="New HTML file name beside this script.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep Python assertions enabled.")
    os.umask(0o077)
    check_replay()
    if args.mode == "review":
        name = Path(args.name)
        if name.name != args.name or name.suffix.lower() != ".html":
            parser.error("Specify a local HTML file name.")
        review(REPLAY, HERE / name)
        print("Wrote", name, "from saved data without a new solve.")
    else:
        create(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, ArithmeticError, OSError, KeyError, TypeError, csv.Error, EOFError) as exc:
        print("Stopped.", exc, file=sys.stderr)
        print("A directory without COMPLETE.sha256 is incomplete.", file=sys.stderr)
        raise SystemExit(2)

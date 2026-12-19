"""Quality report of one scan: one Nanosurf `.nhf` file in, one page out. No reference image, no repeat scan, no other file needed.

    conda run -n microhack python -I copilot/quality/report_page.py scan.nhf [page.png]        # default: scan_quality.png in the current folder

In an Anaconda Prompt: conda activate microhack, then python -I copilot\\quality\\report_page.py scan.nhf

On the page: the image; a cross-section of surface and tip with the typical height of the structure, the noise and the feedback lag (heights, rms over the whole
scan); the smallest reliable detail (a width, noise and feedback together, see `lateral`), also drawn in a magnified part; a bound on the tip radius; one
sentence on what to change. All other numbers, also the grades, are printed in the terminal.

Error scale. The error signal is not in nm of height; `fit_error_scale` finds the factor from the scan itself. The report card of the 40
Nanosurf files (`results/track_q/report_card.py`) takes the median factor of a run of 8 files, a single file has only its own, so lag and noise
grades differ slightly from the card. --error-scale sets the factor by hand, e.g. the median of a run. If the fit is not
plausible (outside SCALE_OK, or residual above RESIDUAL_MAX; limits set by hand, the 40 files lie at 0.50 to 0.82 and up to 0.10), or the file has no
usable error signal, the grades come from the heights alone and the page says so. The check for smoothed heights does not depend on the factor and
runs whenever there is an error signal: smoothing can spoil the fit, so it must not depend on it. It misses light smoothing (0.5 px) and
smoothing across the lines only.

Tested on the 40 files of the "Roughness silicon" data only (WaveMode, 500 x 500 px, 2 nm per pixel). Other modes and sizes are read if the
loader can read them, but untested. The tip is not assessed.

Self-check (simulation): conda run -n microhack python -I copilot/quality/report_page.py --check
With the data, also against the report card: ... --check <folder with the 40 .nhf files>"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

from copilot.quality import nhf
from copilot.quality.lateral import lateral_limits, tip_limit
from copilot.quality.nhf import plane_level
from copilot.quality.repeat import EDGES_NM, THRESHOLD, level, predict
from copilot.quality.score import fit_error_scale, quality_score

__all__ = ["assess", "page", "load"]

SCALE_OK = (0.2, 2.0)
RESIDUAL_MAX = 0.3
CLOSE = 0.02                                # grades nearer than this are called equal
SIZE_NM = np.sqrt(np.array(EDGES_NM[:-1]) * np.array(EDGES_NM[1:]))
KEYS = ("height_trace", "height_retrace", "error_trace", "error_retrace")


def load(path) -> dict:
    """The scan; only its heights if the error signal cannot be used (e.g. a setpoint that is not in volt)."""
    try:
        return nhf.load_nhf(path)
    except ValueError as exc:
        d = nhf.load_nhf(path, channels=("height",))
        return dict(d, error_note=str(exc))


def assess(scan: dict, error_scale: float | None = None) -> dict:
    """All numbers of the page. scan: height_trace, height_retrace in nm, pixel_size_nm, optional error_trace, error_retrace."""
    px = scan.get("pixel_size_nm")
    if not px:
        raise ValueError("the file does not give the scan size")
    chans = [scan.get(k) for k in KEYS]
    if any(a is None for a in chans[:2]):
        raise ValueError("forward and backward heights are needed")
    if not all(np.isfinite(a).all() for a in chans if a is not None):
        raise ValueError("the images hold invalid values (is the scan complete?)")
    note, scale, raw_ok = "", error_scale, None
    if chans[2] is None or chans[3] is None:
        note, scale = "no usable error signal", None
    else:
        raw_ok = quality_score(*chans, pixel_size_nm=px)["raw_ok"]                 # before the fit and with any factor: the result is the same
    if raw_ok is not None and scale is None:
        fit = fit_error_scale(*chans)
        scale = fit["error_scale"]
        if not (SCALE_OK[0] <= scale <= SCALE_OK[1] and fit["residual"] <= RESIDUAL_MAX):
            note, scale = f"error signal does not fit the heights (factor {scale:.2f}, residual {fit['residual']:.2f})", None
    q = (quality_score(*chans[:2], pixel_size_nm=px) if scale is None else quality_score(*chans, pixel_size_nm=px, error_scale=scale))
    out = {k: q[k] for k in ("noise_grade", "lag_grade", "within", "noise_nm", "tracking_nm", "signal_nm", "wander_nm", "lag_assessed", "mostly_noise")}
    out.update(raw_ok=raw_ok, error_scale=scale, note=note, curve=np.full(len(SIZE_NM), math.nan), detail_nm=math.nan, detail_at_limit=False)
    if abs((scan.get("pixel_size_y_nm") or px) / px - 1) < 0.01:                    # the detail bands need square pixels
        p = predict(*chans[:2], px)
        seen = np.flatnonzero(np.isfinite(p["curve"]))                             # bands this pixel and image size can show
        out["curve"] = p["curve"]
        if seen.size and seen[0] == 0:
            out["detail_nm"] = p["trusted_nm"]
            out["detail_at_limit"] = bool(np.all(p["curve"][seen] >= THRESHOLD))
    out["detail_text"] = ("not available for this pixel or image size" if math.isnan(out["detail_nm"]) else "none: no detail size is expected to repeat"
                          if math.isinf(out["detail_nm"]) else ("at most " if out["detail_at_limit"] else "") + f"{out['detail_nm']:.1f} nm")
    out.update({f"lateral_{k}": v for k, v in lateral_limits(*(chans if scale is not None else chans[:2]), pixel_size_nm=px, error_scale=scale or 1.0).items()})
    out.update(tip_radius_nm=math.nan, tip_size_nm=math.nan)
    if px <= 2.5 and out["signal_nm"] < 1.0 and abs((scan.get("pixel_size_y_nm") or px) / px - 1) < 0.01 and raw_ok is not False and not out["mostly_noise"]:      # nothing else was tested
        tip = tip_limit(*chans[:2], px)
        out.update(tip_radius_nm=tip["radius_nm"], tip_size_nm=tip["size_nm"])
    out["verdict"] = _verdict(out)
    return out


def _verdict(q: dict) -> str:
    """One sentence for a reader who does not know the method."""
    if q["raw_ok"] is False:
        return "This image was smoothed after the scan: use the original file."
    if math.isnan(q["noise_grade"]):
        return "This scan cannot be judged."
    if q["mostly_noise"]:
        return "Mostly noise: the noise is at least as strong as the structure."
    if not q["lag_assessed"]:
        return "Only the noise could be judged in this scan."
    gap = q["noise_grade"] - q["lag_grade"]
    if abs(gap) < CLOSE:
        return "Noise and slow feedback limit this scan about equally."
    return "To improve this scan: scan slower or raise the gain." if gap > 0 else "To improve this scan: reduce the noise, for example by averaging."


def _nice(length: float) -> float:
    """Largest of 1, 2, 5 x 10^n that is not longer."""
    ten = 10.0 ** math.floor(math.log10(length))
    return max(m * ten for m in (1, 2, 5) if m * ten <= length * (1 + 1e-9))


def _length(nm: float) -> str:
    return f"{nm / 1000:g} \u00b5m" if nm >= 1000 else f"{nm:g} nm"


def _size_text(v: float, finest: float = 0.0) -> str:
    return ("≤ " if v <= finest * 1.001 else "") + (f"{v:.0f} nm" if v >= 9.95 else f"{v:.1f} nm")


# layout f, from the design brief `results/supervisor/report_page_design_brief.md`: inches, type sizes in pt, colour roles
W_IN, H_IN, MARGIN, FONTS = 7.2, 4.05, 0.26, ["Segoe UI", "Arial", "DejaVu Sans"]
F_INK, F_GREY, F_RULE, F_BLUE, F_BAND, F_ORANGE, F_GROUND, F_EDGE = "#1a1a1a", "#5c5c5c", "#c9c9c9", "#1f6fd0", "#bcd6f5", "#d55e00", "#e3ddd3", "#7d756a"
HEAD, HERO, NUMBER, LABEL, SMALL = 16, 22, 12.5, 9, 7.5


def _trailing(true, step: float, gap: float, where, smooth: float):
    """Recorded line: the surface smoothed by a first-order lag and delayed until the largest height error in `where` is `gap`."""
    soft, a = np.empty_like(true), step / (smooth + step)
    soft[0] = true[0]
    for i in range(1, len(true)):
        soft[i] = soft[i - 1] + a * (true[i] - soft[i - 1])
    x = np.arange(len(true)) * step
    low, high = 0.0, 14.0
    for _ in range(30):
        mid = (low + high) / 2
        low, high = (mid, high) if (np.interp(x - mid, x, soft) - true)[where].max() < gap else (low, mid)
    return np.interp(x - high, x, soft)


def _profile(ax, q: dict) -> None:
    """Cross-section with one bump. Noise band and feedback gap have their measured proportion to the height of the structure. The width only marks the size:
    sideways nothing is to scale, and the 0.7 of the definition in `lateral` is not drawn (the heights are totals over all widths)."""
    from matplotlib.patches import Polygon
    k = 10.0 / q["signal_nm"]
    noise = min(q["noise_nm"] * k, 6.0)
    lag = min(q["tracking_nm"] * k, 8.0) if math.isfinite(q["tracking_nm"]) else 0.0
    x, middle, half, floor = np.linspace(0, 106, 2121), 50.0, 19.0, -16.5
    true = np.where(abs(x - middle) < half, 5.0 * (1 + np.cos(np.pi * (x - middle) / half)), 0.0)
    seen = _trailing(true, x[1], lag, x > middle, 3.0) if lag else true
    ax.set(xlim=(0, 106), ylim=(floor, 20.5))
    ax.fill_between(x, floor, true, color=F_GROUND, lw=0)
    ax.fill_between(x, seen - noise, seen + noise, color=F_BAND, alpha=0.7, lw=0)
    ax.plot(x, true, color=F_EDGE, lw=1.1)
    ax.plot(x, seen, color=F_BLUE, lw=1.8)

    def arrow(a, b, color, lw=1.3):
        ax.annotate("", a, b, arrowprops=dict(arrowstyle="<->", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7))

    def label(px, py, value, name, ha="center"):
        ax.text(px, py, value, fontsize=NUMBER, weight="bold", ha=ha, va="bottom")
        ax.text(px, py - 0.3, name, fontsize=LABEL, ha=ha, va="top")
    arrow((8, -noise), (8, noise), F_BLUE, 1.4)
    label(0.5, 10.4, f"{q['noise_nm']:.2f} nm", "noise", "left")
    arrow((middle, 0), (middle, 10), F_INK, 1.5)
    label(middle - 8, 15.6, f"{q['signal_nm']:.2f} nm", "typical height")
    i = int(np.argmax(seen - true)) if lag else int(np.searchsorted(x, middle + 9))
    tx, ty = float(x[i]), float(seen[i])
    ax.add_patch(Polygon([[tx, ty], [tx - 3.2, ty + 10.5], [tx + 3.2, ty + 10.5]], closed=True, facecolor="#4d4d4d", edgecolor="none"))
    ax.text(tx, ty + 8.2, "tip", fontsize=SMALL, color="white", ha="center", va="center")
    ax.annotate("", (tx + 13, ty + 9.6), (tx + 5, ty + 9.6), arrowprops=dict(arrowstyle="-|>", color=F_GREY, lw=0.9, mutation_scale=7))
    ax.text(tx + 14, ty + 9.6, "scan", fontsize=SMALL, color=F_GREY, va="center")
    if lag:
        arrow((tx, true[i]), (tx, ty), F_ORANGE, 1.6)
        ax.plot([tx, 80], [(ty + true[i]) / 2 + 1.2, 10.0], color=F_ORANGE, lw=0.8)
    label(81, 10.4, f"{q['tracking_nm']:.2f} nm" if lag else "not measured", "feedback lag", "left")
    both, low = q["lateral_both_nm"], -8.6
    for edge in (middle - half, middle + half):
        ax.plot([edge, edge], [-0.4, low - 0.8], color=F_INK, lw=0.7, ls=(0, (2, 2)))
    arrow((middle - half, low), (middle + half, low), F_INK)
    ax.text(middle, low - 1.0, _size_text(both, q["lateral_finest_nm"]) if both < 199 else "none", fontsize=NUMBER, weight="bold", ha="center", va="top")


def _draw(scan: dict, q: dict, z, limits, px: float, py: float, path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    def box(x, y, w, h):
        ax = fig.add_axes([x / W_IN, y / H_IN, w / W_IN, h / H_IN])
        ax.set_axis_off()
        return ax

    def text(x, y, s, **kw):
        return fig.text(x / W_IN, y / H_IN, s, va="baseline", **kw)

    def scale_bar(ax, width, bar, name, size, plate):
        ax.add_patch(Rectangle((0.04 * width, 0.04 * width), max(plate[0] * width, bar + 0.07 * width), plate[1] * width, facecolor="white", edgecolor="none"))
        ax.plot([0.075 * width, 0.075 * width + bar], [0.08 * width] * 2, color=F_INK, lw=2.6, solid_capstyle="butt")
        ax.text(0.075 * width, 0.11 * width, name, fontsize=size, va="bottom")
    with plt.rc_context({"font.family": FONTS, "text.color": F_INK}):
        fig = plt.figure(figsize=(W_IN, H_IN), facecolor="white")
        text(MARGIN, 3.74, f"Scan quality  |  {scan.get('name', 'scan')}", fontsize=LABEL, color=F_GREY)
        text(MARGIN, 3.40, q["verdict"], fontsize=HEAD, weight="bold")
        text(MARGIN, 0.14, "Judged from this one scan, without a reference. Sketch, not to scale.", fontsize=SMALL, color=F_GREY)
        side, y0, cut = 2.82, 0.40, 1.06
        ny, nx = z.shape
        wide, high = nx * px, ny * py
        a = box(MARGIN, y0, side, side)
        a.imshow(z, cmap="gray", vmin=limits[0], vmax=limits[1], origin="lower", extent=(0, wide, 0, high), interpolation="nearest")
        a.set_anchor("NW")
        scale_bar(a, wide, _nice(wide / 4), _length(_nice(wide / 4)), LABEL, (0.26, 0.15))
        x1 = MARGIN + side + 0.30
        both, void = q["lateral_both_nm"], q["raw_ok"] is False or not math.isfinite(q["lateral_both_nm"]) or not q["signal_nm"] > 0
        if void:
            text(x1, 2.2, "not judged", fontsize=HERO, weight="bold", color=F_GREY)
        else:
            _profile(box(x1, y0 + cut + 0.20, W_IN - MARGIN - x1, side - cut - 0.20), q)
            fig.add_artist(plt.Line2D([x1 / W_IN, (W_IN - MARGIN) / W_IN], [(y0 + cut + 0.10) / H_IN] * 2, color=F_RULE, lw=0.6))
            reliable = both < 199
            n = int(np.clip(round((6 * both if reliable else 0.1 * wide) / px), 24, min(nx, ny) // 3))
            i, j, w = (ny - n) // 2, (nx - n) // 2, n * px
            for color, lw in (("white", 2.6), (F_INK, 1.2)):
                a.add_patch(Rectangle((j * px, i * py), w, n * py, fill=False, edgecolor=color, lw=lw))
            c = box(x1, y0, cut, cut)
            c.imshow(z[i:i + n, j:j + n], cmap="gray", vmin=limits[0], vmax=limits[1], origin="lower", extent=(0, w, 0, n * py), interpolation="nearest")
            c.add_patch(Rectangle((0, 0), w, n * py, fill=False, edgecolor=F_INK, lw=2.4))
            size = _size_text(both, q["lateral_finest_nm"]) if reliable else "none"
            if reliable:
                scale_bar(c, w, both, size, SMALL, (0.40, 0.20))
            tx = x1 + cut + 0.16
            hero = text(tx, y0 + 0.66, size, fontsize=HERO, weight="bold")
            fig.canvas.draw()
            after = hero.get_window_extent().x1 / fig.dpi + 0.1
            text(after, y0 + 0.78, "smallest", fontsize=LABEL)
            text(after, y0 + 0.64, "reliable detail", fontsize=LABEL)
            r = q["tip_radius_nm"]
            if math.isfinite(r):
                text(tx, y0 + 0.24, "Tip error unknown" if r <= 40 else "Tip shape: hardly known", fontsize=LABEL + 1, weight="bold")
                text(tx, y0 + 0.07, f"radius at most {r:.0f} nm", fontsize=SMALL, color=F_GREY)
            else:
                text(tx, y0 + 0.24, "Tip shape: not known", fontsize=LABEL + 1, weight="bold")
        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)


def page(scan: dict, q: dict, path) -> None:
    """Image left, cross-section with the numbers of this scan right, below it the magnified part and the result."""
    import matplotlib
    matplotlib.use("Agg")
    z = level(plane_level(np.asarray(scan["height_trace"], float)))
    px = scan["pixel_size_nm"]
    _draw(scan, q, z, np.percentile(z, (0.5, 99.5)), px, scan.get("pixel_size_y_nm") or px, path)


def show(name: str, q: dict) -> str:
    """The numbers behind the page, for the terminal."""
    lag = "lag not measurable" if math.isnan(q["tracking_nm"]) else f"feedback lag {q['tracking_nm']:.3f} nm"
    scale = "heights alone, " + q["note"] if q["error_scale"] is None else f"error factor {q['error_scale']:.3f}"
    return (f"{name}: noise grade {q['noise_grade']:.2f}, lag grade {q['lag_grade']:.2f}, smallest repeatable detail {q['detail_text']}\n"
            f"  rms: structure {q['signal_nm']:.3f} nm, noise {q['noise_nm']:.3f} nm, {lag}; line wander {q['wander_nm']:.2f} nm, not graded\n"
            f"  lateral, limited by: noise {q['lateral_noise_nm']:.1f} nm, feedback {q['lateral_feedback_nm']:.1f} nm, both {q['lateral_both_nm']:.1f} nm; tip radius at most {q['tip_radius_nm']:.0f} nm, size at most {q['tip_size_nm']:.1f} nm\n"
            f"  check for smoothing { {True: 'passed', False: 'FAILED', None: 'not possible'}[q['raw_ok']]} ({scale})\n{q['verdict']}")


def _against_card(folder, report) -> None:
    """Every file alone against `report_card.csv`, where the error factor is the median of the run."""
    from scipy import ndimage
    with open(ROOT / "results/track_q/report_card.csv", encoding="utf-8") as f:
        card = {r["file"]: r for r in csv.DictReader(f)}
    rows = []
    for p in nhf.list_files(folder):
        if p.stem not in card:
            continue
        q, r = assess(load(p)), card[p.stem]
        rows.append((p.stem, r["run"], q["lag_grade"] - float(r["lag_grade"]), q["noise_grade"] - float(r["noise_grade"]), q["detail_nm"] / float(r["trusted_detail_predicted_nm"]) - 1,
                     str(q["raw_ok"]) == r["raw_data_check"], q["noise_grade"] > q["lag_grade"], q["error_scale"] is not None, q["lag_grade"]))
    lag, noise, detail = (np.array([r[i] for r in rows]) for i in (2, 3, 4))
    for name, d in (("lag", lag), ("noise", noise)):
        i = int(np.argmax(np.abs(d)))
        print(f"     {name} grade, single file minus report card: median size {np.median(np.abs(d)):.4f}, 95 % below {np.percentile(np.abs(d), 95):.4f}, largest {d[i]:+.4f} "
              f"({rows[i][0]})")
    for run in dict.fromkeys(r[1] for r in rows):
        v = [r[8] for r in rows if r[1] == run]
        print(f"     {run}: lag grade of single files {min(v):.3f} to {max(v):.3f}")
    smoothed = []
    for p in nhf.list_files(folder):
        d = load(p)
        smoothed.append(assess(dict(d, **{k: ndimage.gaussian_filter(d[k], 1.0) for k in KEYS[:2]}))["raw_ok"] is False)
    report("real files smoothed by 1 px", all(smoothed), f"recognised in {sum(smoothed)} of {len(smoothed)}")
    report("same files as the card", len(rows) == len(card) == 40, f"{len(rows)} files")
    report("grades near the card", np.abs(lag).max() < 0.03 and np.abs(noise).max() < 0.03, "all within 0.03")
    report("detail as in the card", np.abs(detail).max() < 1e-3, f"largest difference {100 * np.abs(detail).max():.2f} %")
    report("raw-data check, limiting part, own error factor", all(r[5] and r[6] and r[7] for r in rows), "same raw-data result, lag named first, fit plausible in every file")


def _self_check(folder=None) -> int:
    from scipy import ndimage

    from copilot.samples.silicon_wave import silicon_wave_scan
    fails = []

    def report(tag, ok, text):
        print(f"{'ok  ' if ok else 'FAIL'} {tag}: {text}", flush=True)
        if not ok:
            fails.append(tag)

    s = silicon_wave_scan(1)
    scan = {"name": "simulated", "pixel_size_nm": 2.0, **{k: s[k] for k in KEYS}}
    q = assess(scan)
    report("simulated scan", q["raw_ok"] is True and q["error_scale"] is not None and q["lag_assessed"], show("simulated", q).replace("\n", " "))
    f = assess(dict(scan, **{k: ndimage.gaussian_filter(s[k], 1.5) for k in KEYS[:2]}))
    report("smoothed heights", f["raw_ok"] is False and f["error_scale"] is None and "smoothed" in f["verdict"], f"{f['verdict']} ({f['note']})")
    h = assess({k: v for k, v in scan.items() if not k.startswith("error")})
    report("no error signal", h["raw_ok"] is None and h["error_scale"] is None and "no usable" in h["note"] and abs(h["noise_grade"] - q["noise_grade"]) < 0.05,
           f"noise {h['noise_grade']:.2f}, lag {h['lag_grade']:.2f}")
    rng = np.random.default_rng(0)
    r = assess(dict(scan, **{k: rng.normal(0, 0.1, s[k].shape) for k in KEYS}))
    report("pure noise", r["error_scale"] is None and r["mostly_noise"] and math.isinf(r["detail_nm"]), f"{r['verdict']} {r['note']}; detail {r['detail_text']}")
    w = assess(dict(scan, pixel_size_nm=10.0))
    report("coarse pixels", math.isfinite(w["detail_nm"]) and w["detail_nm"] > 15, f"10 nm per pixel: detail {w['detail_text']}")
    with tempfile.TemporaryDirectory() as tmp:
        for i, (x, y) in enumerate(((scan, q), (scan, f), (scan, r), ({k: v for k, v in scan.items() if not k.startswith("error")}, h))):
            page(x, y, Path(tmp) / f"{i}.png")
        report("pages", all((Path(tmp) / f"{i}.png").stat().st_size > 20_000 for i in range(4)), "4 pages written")
    if folder:
        _against_card(folder, report)
    print(f"FAILED: {', '.join(fails)}" if fails else "all checks passed")
    return 1 if fails else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Quality report of one Nanosurf .nhf scan: one page, no reference needed.")
    ap.add_argument("scan", nargs="?", help="the .nhf file; with --check: folder with the 40 files (optional)")
    ap.add_argument("out", nargs="?", help="picture to write (.png or .pdf); default <scan>_quality.png in the current folder")
    ap.add_argument("--error-scale", type=float, help="nm of height per nm of the error signal; default: fitted from the scan")
    ap.add_argument("--check", action="store_true", help="self-check")
    args = ap.parse_args(argv)
    if args.check:
        return _self_check(args.scan)
    if not args.scan:
        ap.error("give a .nhf file")
    try:
        scan = load(args.scan)
        q = assess(scan, args.error_scale)
    except (OSError, ValueError, KeyError) as exc:
        print(f"cannot grade {args.scan}: {exc}", file=sys.stderr)
        return 1
    if "error_note" in scan:
        q["note"] = "no usable error signal"
    out = Path(args.out or f"{scan['name']}_quality.png")
    page(scan, q, out)
    print(show(scan["name"], q) + f"\npage: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

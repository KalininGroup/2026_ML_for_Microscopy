"""Create the Phase 2 figures and compact tables from reviewed aggregates only.

From the project root, run .venv/bin/python -m notes.phase2.figures NEW_OUTPUT_DIRECTORY.
Uses no raw inputs, answers, models, row predictions, runner or key.
"""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path("results/curated/phase2")
SPECS = ("baseline/official", "a1/extension", "a2/window2", "a3/core", "a4/direct")
LABELS = ("Official", "A1  Extension", "A2  Window2", "A3  Core", "A4  Direct")
SHORT = dict(zip(SPECS, ("Official", "A1", "A2", "A3", "A4"), strict=True))
LEVELS = ("easy", "medium", "hard")
FAMILIES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
NAVY, BLUE, TEAL, ORANGE = "#142e46", "#38628f", "#006e66", "#b2491d"
GRAY, LINE, PALE = "#495f72", "#d8e2e9", "#f1f6f8"
MATRIX = LinearSegmentedColormap.from_list("rate", ["#f5f8fa", "#d6e9eb", "#75bfb9", "#00655f"])
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": NAVY,
                     "axes.labelcolor": GRAY, "xtick.color": GRAY, "axes.spines.top": False,
                     "axes.spines.left": False, "axes.spines.right": False, "axes.edgecolor": LINE,
                     "svg.fonttype": "none", "svg.hashsalt": "cascade-v1-phase2"})


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def percent(x, n, places=1):
    value = Decimal(int(x) * 100) / Decimal(n)
    return str(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)) + "%"


def validate(h):
    """Cross-check score totals and contrasts independently using only published cells."""
    r = h["record"]
    assert h["n"] == 240 and r["split"] == "holdout" and r["status"] == "complete"
    assert r["revision"] == "5c2cd1cced3e16f2385714a33890a387f4a08189"
    assert tuple(h["groups"]["all/all"]) == SPECS
    totals = {}
    for spec in SPECS:
        groups = h["groups"]
        levels = [groups[f"{l}/all"][spec] for l in LEVELS]
        full = groups["all/all"][spec]
        for l in ("all", *LEVELS):
            cells = [groups[f"{l}/{f}"][spec] for f in FAMILIES]
            assert all(c["n"] == (60 if l == "all" else 20) for c in cells)
            for key in ("n", "near_n", "exact_n", "ratio_n"):
                assert groups[f"{l}/all"][spec][key] == sum(c[key] for c in cells)
            for key in ("theta_mae_deg", "eps_mae"):
                assert math.isclose(groups[f"{l}/all"][spec][key], sum(c[key] for c in cells) / 4)
        for key in ("n", "near_n", "exact_n", "ratio_n"):
            assert full[key] == sum(c[key] for c in levels)
        ticks = sum(w * row["near_n"] for w, row in enumerate(levels, 1))
        assert ticks == h["analysis"]["methods"][spec]["ticks"]
        assert math.isclose(ticks / 480, r["outputs"][spec]["metrics"]["overall"])
        totals[spec] = ticks
    for c in h["analysis"]["contrasts"]:
        assert c["ticks"] == totals[c["lhs"]] - totals[c["rhs"]]
        assert sum(c["near"].values()) == sum(c["exact"].values()) == 240
        # Direct integer enumeration of weighted sign multiplicities.
        hist = {0: 1}
        for weight, k in enumerate(c["discord_by_level"], 1):
            for _ in range(k):
                nxt = {}
                for pos, count in hist.items():
                    for new in (pos - weight, pos + weight):
                        nxt[new] = nxt.get(new, 0) + count
                hist = nxt
        tail = sum(x for pos, x in hist.items() if abs(pos) >= abs(c["ticks"]))
        assert math.isclose(tail / sum(hist.values()), c["p_exchange"], rel_tol=1e-12)


def tables(h, folder):
    """One compact JSON object of flat method, stratum, replay and contrast tables."""
    rows, strata, replays, contrasts = [], [], [], []
    for population, data in (("holdout", h), ("dev", read("development"))):
        for cell, methods in data["groups"].items():
            level, profile = cell.split("/")
            for spec in SPECS:
                v = methods[spec]
                row = dict(population=population, method=spec, level=level, profile=profile,
                           **{k: x for k, x in v.items() if not isinstance(x, dict)})
                for name in ("near", "exact"):
                    for side in ("gained", "lost", "neither", "both"):
                        row[f"{name}_{side}_vs_base"] = v[f"{name}_vs_baseline"][side]
                if cell != "all/all":
                    strata.append(row)
                    continue
                row.update(data["timing"][spec])
                row["delta_weighted"] = v["weighted_near"] - methods[SPECS[0]]["weighted_near"]
                if population == "holdout":
                    ci = h["analysis"]["methods"][spec]
                    row.update(ticks=ci["ticks"], weighted_low95=ci["weighted_ci95"][0],
                               weighted_high95=ci["weighted_ci95"][1], exact_low95=ci["exact_ci95"][0],
                               exact_high95=ci["exact_ci95"][1])
                rows.append(row)
    for r in read("tuning")["replays"]:
        spec = r["target"]
        out = r["outputs"][spec]
        m = out["metrics"]
        replays.append(dict(method=spec, run_id=r["id"], seed=r["configs"][spec]["seed"],
                            prediction_seconds=out["seconds"], weighted_near=m["overall"],
                            **{f"{lev}_{k}_n": round(m[lev][k] * 20)
                               for lev in LEVELS for k in ("near", "exact")}))
    for c in h["analysis"]["contrasts"]:
        row = {k: v for k, v in c.items() if not isinstance(v, (list, dict))}
        for name in ("ci95", "ci99", "fixed_mix_ci95", "exact_ci95"):
            row[name + "_lo"], row[name + "_hi"] = c[name]
        for name in ("near", "exact"):
            row.update({name + "_" + k: v for k, v in c[name].items()})
        contrasts.append(row)
    assert (len(rows), len(strata), len(replays), len(contrasts)) == (10, 190, 28, 5)
    result = dict(freeze=h["record"]["revision"], confirmation=h["record"]["id"],
                  units="Rates, differences and interval limits are fractions. Times include worker setup.",
                  decision=h["analysis"]["recommendation"], overall=rows, strata=strata,
                  holdout_contrasts=contrasts, tuning_replays=replays)
    (folder / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def label(fig, x, y, s, size=11, color=NAVY, bold=False, align="left"):
    fig.text(x, y, s, va="center", ha=align, fontsize=size, color=color,
             weight="bold" if bold else "normal")


def frame(h, index, heading, subhead, note):
    fig = plt.figure(figsize=(12.8, 7.2), facecolor="white")
    label(fig, .041, .941, f"CASCADE HUNTERS     /     SYNTHETIC CONFIRMATION     /     {index:02d}", 10, TEAL, True)
    label(fig, .959, .941, "240 MAPS     ·     81 DISTINCT IPT TRIPLES", 9.5, GRAY, True, "right")
    label(fig, .04, .86, heading, 22, NAVY, True)
    label(fig, .041, .792, subhead, 12, GRAY)
    fig.add_artist(Line2D([.041, .959], [.115, .115], color=LINE, lw=1.1))
    label(fig, .041, .076, note, 10, GRAY)
    label(fig, .041, .033, "Run  " + h["record"]["id"], 8.5, GRAY)
    label(fig, .959, .033, "cascade-v1     /     17 DEC 2026", 8.5, GRAY, False, "right")
    return fig


def row_y(i):
    return .67 - (i + .5) * .095


def row_labels(fig, labels=LABELS):
    for i, name in enumerate(labels):
        if i % 2 == 0:
            fig.add_artist(Rectangle((.035, row_y(i) - .0475), .93, .095,
                                     facecolor=PALE, lw=0, zorder=-5))
        label(fig, .043, row_y(i), name, 11.4, NAVY, True)


def axis(fig, x, width, low, high, ticks):
    ax = fig.add_axes([x, .195, width, .475], facecolor="none")
    ax.set(ylim=(4.5, -.5), xlim=(low, high), yticks=[], xticks=ticks)
    ax.tick_params(axis="x", length=0, labelsize=10, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, lw=.9)
    return ax


def recovery(h):
    fig = frame(h, 1, "A1 and A4 tie on score. A4 has 14 more exact hits.",
                "Easy, medium and hard hits earn 1, 2 and 3 points respectively. Pooled recovery counts each map once.",
                "Left whiskers show pointwise 95% intervals from 20,000 paired, difficulty-stratified resamples with seed 3102.")
    row_labels(fig)
    label(fig, .198, .71, "Weighted near hits (%)", 12, NAVY, True)
    label(fig, .58, .71, "Pooled recovery (%)", 12, NAVY, True)
    label(fig, .805, .71, "■  Exact", 10.5, ORANGE, True)
    label(fig, .895, .71, "●  Near", 10.5, TEAL, True)
    left = axis(fig, .197, .245, 75, 101, [75, 80, 85, 90, 95, 100])
    right = axis(fig, .60, .307, 70, 100, [70, 75, 80, 85, 90, 95, 100])
    for i, spec in enumerate(SPECS):
        a = h["analysis"]["methods"][spec]
        r = h["groups"]["all/all"][spec]
        lo, hi = a["weighted_ci95"]
        left.plot([100*lo, 100*hi], [i, i], color=BLUE, lw=2.6, marker="|", ms=10, mew=1.5)
        left.plot(100*a["ticks"]/480, i, "D", ms=8, color=NAVY, mec="white")
        label(fig, .532, row_y(i), percent(a["ticks"], 480, 2), 12, NAVY, True, "right")
        x1, x2 = 100*r["exact"], 100*r["near"]
        right.plot([x1, x2], [i, i], lw=2.5, color="#9aaeba")
        for x, key, color, marker, pos, align in (
                (x1, "exact_n", ORANGE, "s", -9, "right"), (x2, "near_n", TEAL, "o", 9, "left")):
            right.plot(x, i, marker, color=color, ms=8, mec="white", clip_on=False)
            right.annotate(percent(r[key], 240), (x, i), xytext=(pos, 0), textcoords="offset points",
                           ha=align, va="center", fontsize=10.8, color=color, weight="bold")
    return fig


def contrasts(h):
    fig = frame(h, 2, "A1 and A4 each beat the baseline by 12.5 points",
                "Weighted near-hit differences in percentage points. Thick lines show 95% intervals and thin caps show 99% intervals.",
                "20,000 paired draws within difficulty, seed 3102. Bonferroni 99% intervals and Holm adjustment cover all five contrasts.")
    checks = h["analysis"]["contrasts"]
    row_labels(fig, [f"{SHORT[c['lhs']]} − {SHORT[c['rhs']]}" for c in checks])
    label(fig, .198, .71, "Difference (points)", 11.5, NAVY, True)
    for x, name in ((.678, "Estimate"), (.818, "99% interval"), (.946, "Holm p")):
        label(fig, x, .71, name, 11.5, NAVY, True, "right")
    ax = axis(fig, .195, .388, -5.5, 21, [-5, 0, 5, 10, 15, 20])
    ax.axvline(0, color=GRAY, lw=1.4)
    for i, c in enumerate(checks):
        color = TEAL if c["resolved_direction"] else BLUE
        lo, hi = [100*x for x in c["ci99"]]
        ax.plot([lo, hi], [i, i], lw=1.4, color=color, marker="|", ms=11, mew=1.5)
        ax.plot([100*x for x in c["ci95"]], [i, i], color=color, lw=5)
        ax.plot(c["delta"]*100, i, marker="D", ms=8, mec="white", color=NAVY)
        label(fig, .678, row_y(i), f"{c['delta']*100:+.2f}" if c["ticks"] else "0.00",
              12, color, True, "right")
        label(fig, .818, row_y(i), f"[{lo:.2f}, {hi:.2f}]".replace("-", "−"), 11, NAVY, False, "right")
        label(fig, .946, row_y(i), f"{c['p_holm']:.3g}", 11, color, True, "right")
    return fig


def strata(h, hard=False):
    if hard:
        fig = frame(h, 4, "Hard maps reveal different errors for A1 and A4",
                    "Hard cases only. Each column contains 20 maps. The top number is the near-hit count and the lower one is exact.",
                    "Darker shading indicates more near hits. One case moves a cell by 5 percentage points. All comparisons are descriptive.")
        cells = ["hard/" + f for f in FAMILIES]
        titles = ["Miscalibrated", "Mixed", "Noisy tip", "Warm broadening"]
    else:
        fig = frame(h, 3, "A1 and A4 miss only miscalibrated and mixed maps",
                    "Each cell shows the near-hit rate above the exact recovery rate. Both count each map once.",
                    "Darker shading indicates higher near-hit rates. Difficulty and family columns summarize the same cohort. Descriptive only.")
        cells = [l + "/all" for l in LEVELS] + ["all/" + f for f in FAMILIES]
        titles = ["Easy", "Medium", "Hard", "Miscalibrated", "Mixed", "Noisy tip", "Warm broad"]
        label(fig, .35, .715, "DIFFICULTY    /    80 PER LEVEL", 10, GRAY, True, "center")
        label(fig, .744, .715, "DISTORTION    /    60 PER FAMILY", 10, GRAY, True, "center")
    left, gap = .192, 0 if hard else .019
    step = (.962 - left - gap) / len(cells)
    top, height = (.670, .103) if hard else (.622, .094)
    for i, spec in enumerate(SPECS):
        y = top - height*(i+.5)
        label(fig, .041, y, LABELS[i], 11.6, NAVY, True)
        for j, (title, cell) in enumerate(zip(titles, cells, strict=True)):
            x = left + step*(j+.5) + (gap if j >= 3 else 0)
            if i == 0:
                label(fig, x, top+.033, title, 10.4 if not hard else 11.3, NAVY, True, "center")
            r = h["groups"][cell][spec]
            intensity = (r["near"] - (.50 if hard else .75)) / (.50 if hard else .25)
            bg = MATRIX(max(0., min(1., intensity)))
            color = "white" if intensity >= .81 else "#071725"
            fig.add_artist(Rectangle((x-step/2+.0014, y-height/2+.0025), step-.0028,
                                     height-.005, color=bg, lw=0))
            near = str(r["near_n"]) if hard else percent(r["near_n"], r["n"])
            exact = str(r["exact_n"]) if hard else percent(r["exact_n"], r["n"])
            label(fig, x, y+.013, near, 14, color, True, "center")
            label(fig, x, y-.020, "exact  " + exact, 9.6, color, False, "center")
    return fig


def errors(h):
    fig = frame(h, 5, "A4 minimizes angle error and time. A1 leads on ε and ratio.",
                "Smaller values are better in all four panels. The time includes isolated worker startup and model construction.",
                "Mean absolute errors pool all 240 cases. Ratio errors count incorrect w₀/w₁. Timing is one CPU run and excludes training.")
    row_labels(fig)
    params = [
        ("θ error", "millidegrees", "theta_mae_deg", 1000, 10, [0, 5, 10], ".2f"),
        ("ε error", "screening units", "eps_mae", 1, .08, [0, .04, .08], ".4f"),
        ("Ratio errors", "maps out of 240", "ratio_n", 1, 12, [0, 6, 12], "d"),
        ("Prediction", "seconds per 240 maps", "prediction_seconds", 1, 55, [0, 25, 50], ".2f"),
    ]
    for j, (title, unit, key, scale, high, ticks, fmt) in enumerate(params):
        x = .196 + .195*j
        label(fig, x, .725, title, 12, NAVY, True)
        label(fig, x, .69, unit, 10, GRAY)
        ax = axis(fig, x, .116, 0, high, ticks)
        vals = []
        for spec in SPECS:
            r = h["groups"]["all/all"][spec]
            if key == "prediction_seconds":
                value = h["timing"][spec][key]
            elif key == "ratio_n":
                value = r["n"] - r[key]
            else:
                value = r[key] * scale
            vals.append(value)
        for i, value in enumerate(vals):
            color = TEAL if value == min(vals) else BLUE
            ax.barh(i, value, height=.27, color=color)
            label(fig, x+.176, row_y(i), format(value, fmt), 11, color, True, "right")
    return fig


def export(fig, out):
    fig.savefig(out.with_suffix(".png"), dpi=220, metadata={"Software": "Cascade Hunters"})
    vector = out.with_suffix(".svg")
    fig.savefig(vector, metadata={"Date": None, "Creator": "Cascade Hunters"})
    vector.write_text("\n".join(s.rstrip() for s in vector.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    if not __debug__:
        raise RuntimeError("Use the standard interpreter with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    assert out.absolute() == out.resolve() and out.resolve().is_relative_to(Path.cwd())
    h = read("holdout")
    validate(h)
    out.mkdir(parents=True, exist_ok=False)
    tables(h, out)
    for stem, plot in (("01-recovery", recovery), ("02-paired", contrasts), ("03-strata", strata),
                       ("04-hard", lambda h: strata(h, hard=True)), ("05-errors-time", errors)):
        export(plot(h), out / stem)
    for path in sorted(out.iterdir()):
        data = path.read_bytes()
        assert len(data) < 2**20
        print(hashlib.sha256(data).hexdigest(), path.name, len(data))


if __name__ == "__main__":
    main()

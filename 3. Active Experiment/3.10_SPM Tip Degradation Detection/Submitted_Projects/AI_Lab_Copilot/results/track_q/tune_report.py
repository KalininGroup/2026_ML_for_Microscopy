"""Report of the optimisation loop `copilot.quality.tune_settings` against the truth (simulation). Run from the repo root:
conda run -n microhack python results/track_q/tune_report.py <first seed> <number of seeds> <out folder>

The loop sees recorded scans and their score only. The truth is added afterwards: the true error of the chosen and the tried scans, and
the best possible setting = the fastest one that keeps contact and whose TRUE error is at most 2 % above the TRUE error of the default setting,
from all settings the loops chose and a grid above them (speed in quarter octaves up to 4 times the fastest chosen one, gain in half
octaves, P gain 0, 0.15, 0.3, setpoint 5 and 10 nm). So it is known to about a quarter octave of speed, 19 %.
Versions of the loop, per sample type and seed:
    all four        integral gain, speed, P gain, setpoint: the loop as it is delivered
    gain + speed, + P gain, + setpoint, speed only      which settings matter
    plain difference    all four, steered by the rms difference of forward and backward pass instead of the score
    bad start           from a quarter of the default gain at 8 times the default speed, with the goal of the default scan; the
                        plain difference gets its own value of the default scan as its goal
Writes tune_report.csv, tune_report.txt and tune_report.png."""
import csv
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

SAME = 1.02                                                # true errors up to 2 % above the default count as equal: one scan's noise
KI = 1000.0 * 2.0 ** np.arange(0, 4.01, 0.5)
SETS = {"all four": ("Ki", "line_rate_hz", "Kp", "setpoint_nm"), "gain + speed": ("Ki", "line_rate_hz"), "gain + speed + P gain": ("Ki", "line_rate_hz", "Kp"),
        "gain + speed + setpoint": ("Ki", "line_rate_hz", "setpoint_nm"), "speed only": ("line_rate_hz",)}


def job(task):
    kind, seed = task
    from copilot.quality import metrics, tune_settings as ts
    from copilot.sim.afm_sim import pixel_mean
    from copilot.sim.dilate import dilate_tips
    given = ts.sample(kind, seed)
    px, ideal = given["pixel_size_nm"], dilate_tips(given["surface"], given["tip"], given["pixel_size_nm"])
    seen = pixel_mean(ideal)
    scan = lambda settings, scan_seed: ts.simulated_scan(ideal, settings, pixel_size_nm=px, loop=given["loop"], noise=given.get("noise"), scan_seed=scan_seed)

    def true(settings, scan_seed):
        s = scan(settings, scan_seed)
        return float(metrics.truth(s["height_trace"], s["height_retrace"], seen, pixel_size_nm=px)["true_err_ideal_lines_nm"]), ts.lost_fraction(s)

    def plain(settings, number):
        s = scan(settings, (seed, number))
        d = (s["height_trace"] - s["height_retrace"])[:, 8:-8]
        return {"error_nm": float(np.std(d - d.mean(axis=1, keepdims=True))), "s_per_line": 1 / settings["line_rate_hz"] + 2 * ts.TURNAROUND_S,
                "lost": ts.lost_fraction(s)}

    loops = {name: ts.optimise(**given, seed=seed, params={k: ts.PARAMS[k] for k in names}) for name, names in SETS.items()}
    full = loops["all four"]
    default, start_s = full["start"]["settings"], full["start"]["s_per_line"]
    loops["plain difference"] = ts.search(plain, default)
    bad = dict(default, Ki=max(default["Ki"] / 4, ts.PARAMS["Ki"].low), line_rate_hz=8 * default["line_rate_hz"])
    loops["bad start"] = ts.optimise(**dict(given, loop=dataclasses.replace(given["loop"], Ki=bad["Ki"]), line_rate_hz=bad["line_rate_hz"]),
                                     target_nm=full["target_nm"], seed=seed + 1000)
    loops["bad start, plain difference"] = ts.search(lambda s, i: plain(s, i + 1000), bad, target_nm=loops["plain difference"]["target_nm"])

    base = float(np.mean([true(default, (seed, 20_000 + i))[0] for i in range(3)]))
    good, rows = [], []                                    # good: (time per line, true error, settings) of what truly reaches the goal
    for name, out in loops.items():
        b = out["best"]
        e = float(np.mean([true(b["settings"], (seed, 30_000 + i))[0] for i in range(3)]))
        s = dict(default, **b["settings"])
        rows.append(dict(sample=kind, seed=seed, loop=name, met=out["met"], scans=len(out["tried"]), rejected=sum(m["rejected"] for m in out["tried"]), **s,
                         times_faster=start_s / b["s_per_line"], estimated_nm=b["error_nm"], target_nm=out["target_nm"], true_nm=e, default_true_nm=base,
                         true_error_ratio=e / base))
        if not b["rejected"] and e <= SAME * base:
            good.append((b["s_per_line"], e, s))
    for number, m in enumerate(full["tried"]):
        m["true_nm"] = true(m["settings"], (seed, number))[0]
    reached = min((g[0], g[2]["line_rate_hz"]) for g in good)[1] if good else default["line_rate_hz"]
    for hz in reached * 2.0 ** np.arange(2.0, 0.1, -0.25):  # from the fastest down: stop at the first speed that reaches the goal
        if good and 1 / hz + 2 * ts.TURNAROUND_S >= min(g[0] for g in good):
            break
        for sp in (5.0, 10.0):
            for kp in (0.0, 0.15, 0.3):
                for ki in KI:
                    s = {"Ki": float(ki), "line_rate_hz": float(hz), "Kp": kp, "setpoint_nm": sp}
                    e, lost = true(s, (seed, 10_000))
                    if lost <= ts.MAX_LOST and e <= SAME * base:
                        good.append((1 / hz + 2 * ts.TURNAROUND_S, e, s))
    top = min(good, key=lambda g: g[:2]) if good else (start_s, base, default)
    for r in rows:
        r.update({f"best_{k}": v for k, v in top[2].items()}, best_times_faster=start_s / top[0])
    return dict(kind=kind, seed=seed, tried=full["tried"], target=full["target_nm"], rows=rows, best=start_s / top[0])


def figure(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from copilot.quality.tune_settings import SAMPLES
    ink, grey, blue, orange = "#191919", "#5a5a5a", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": grey, "xtick.color": grey, "ytick.color": grey})
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.8), sharex="col")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.83, bottom=0.085, wspace=0.17, hspace=0.36)
    for j, kind in enumerate(SAMPLES):
        mine = [r for r in runs if r["kind"] == kind]
        one = mine[0]
        a, b, x = ax[0, j], ax[1, j], np.arange(1, len(one["tried"]) + 1)
        bad = np.array([m["rejected"] for m in one["tried"]])
        est, tru = (np.array([m[k] for m in one["tried"]]) / one["target"] for k in ("error_nm", "true_nm"))
        a.axhline(1, color=ink, lw=1, ls=(0, (4, 3)))
        a.plot(x[~bad], tru[~bad], color=orange, lw=1.6, marker="s", ms=6.5, label="true error (the loop never sees it)")
        a.plot(x[~bad], est[~bad], color=blue, lw=1.6, marker="o", ms=4, label="error estimated by the score (the reward)")
        a.set_ylim(0, 1.15 * max(est[~bad].max(), tru[~bad].max(), 1.2))
        a.plot(x[bad], np.full(bad.sum(), 0.05 * a.get_ylim()[1]), "x", color=ink, ms=6.5, mew=1.5, label="rejected: contact lost")
        a.plot([], [], color=ink, lw=1, ls=(0, (4, 3)), label="goal")
        a.set_title({"silicon": "Rough silicon", "microstructure": "Microstructure", "spikes": "Spikes and pillars"}[kind], loc="left", fontsize=12.5, color=ink, pad=8)
        for r in mine[::-1]:
            fast = [r["tried"][0]["s_per_line"] / r["tried"][m["best_so_far"]]["s_per_line"] for m in r["tried"]]
            b.step(np.arange(1, len(fast) + 1), fast, where="post", color=blue, lw=2.6 if r is one else 1, alpha=1 if r is one else 0.4)
        top = [r["best"] for r in mine]
        b.axhspan(min(top), max(top), color="#e3e3e3", lw=0)
        b.axhline(one["best"], color=ink, lw=1.4)
        b.set(xlabel="scan of the search", ylim=(0, 1.12 * max(top)))
        for p in (a, b):
            p.spines[["top", "right"]].set_visible(False)
            p.spines[["left", "bottom"]].set_color("#c2c2c2")
            p.grid(axis="y", color="#ececec", lw=0.8)
            p.set_axisbelow(True)
            p.xaxis.set_major_locator(MaxNLocator(integer=True))
            p.tick_params(length=0)
    ax[0, 0].set_ylabel("image error (goal = 1)")
    ax[1, 0].set_ylabel("times faster than default")
    fig.legend(*ax[0, 1].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.055, 0.955), ncols=4, frameon=False, fontsize=10)
    fig.text(0.065, 0.965, "The score as a reward: same image error, less scan time (simulation)", fontsize=14, weight="bold")
    others = f", {len(mine) - 1} other surfaces thin" if len(mine) > 1 else ""
    fig.text(0.065, 0.455, f"Blue: best setting found so far (one surface bold{others}). Black: best possible setting, known from the truth (grey: range over the surfaces).",
             fontsize=10)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    from copilot.quality.tune_settings import SAMPLES
    first, n, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    with ProcessPoolExecutor(7) as pool:
        runs = list(pool.map(job, [(k, s) for k in SAMPLES for s in range(first, first + n)]))
    rows = [x for r in runs for x in r["rows"]]
    with open(out / "tune_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    text = [f"Seeds {first}-{first + n - 1}, simulation, median (range) over {n} surfaces. Faster: times faster than the default setting. Error: true error over the true "
            "error of the default setting."]
    for kind in SAMPLES:
        mine = [r for r in rows if r["sample"] == kind]
        m = lambda q, k, d=2: f"{np.median([r[k] for r in q]):.{d}f} ({min(r[k] for r in q):.{d}f}-{max(r[k] for r in q):.{d}f})"
        four = [r for r in mine if r["loop"] == "all four"]
        text.append(f"\n{kind}: best possible {m(four, 'best_times_faster')} times faster, at Ki {m(four, 'best_Ki', 0)}, {m(four, 'best_line_rate_hz')} Hz, Kp {m(four, 'best_Kp')}, "
                    f"setpoint {m(four, 'best_setpoint_nm', 1)} nm")
        for name in dict.fromkeys(r["loop"] for r in mine):
            q = [r for r in mine if r["loop"] == name]
            text.append(f"  {name:28s} met {sum(r['met'] for r in q)}/{n} | faster {m(q, 'times_faster')} | error {m(q, 'true_error_ratio')}, above 1.05 in "
                        f"{sum(r['true_error_ratio'] > 1.05 for r in q)} | scans {m(q, 'scans', 0)}, rejected {m(q, 'rejected', 0)} | Ki {m(q, 'Ki', 0)}, Hz {m(q, 'line_rate_hz')}, "
                        f"Kp {m(q, 'Kp')}, setpoint {m(q, 'setpoint_nm', 1)}")
    print("\n".join(text))
    (out / "tune_report.txt").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    figure(runs, out / "tune_report.png")

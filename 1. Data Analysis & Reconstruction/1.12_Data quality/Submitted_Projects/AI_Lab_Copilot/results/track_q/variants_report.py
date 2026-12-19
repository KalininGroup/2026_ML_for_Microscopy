"""Two variants of the optimisation loop (`copilot.quality.tune_variants`) beside the loop as reported. Simulation. Run from the repo root:
conda run -n microhack python results/track_q/variants_report.py <first seed> <number of seeds> <out folder> [--no-best] [--matched]

Part 1, contact: scans with random settings (150 per sample type and seed), alarm from the recorded signals against the simulator's record.
Part 2, loop: per sample type and seed, from the default settings and from the bad start of `tune_report.py`,
    as reported      all four settings at once, contact from the simulator
    staged           gain and speed first, then P gain and setpoint
    signals          as reported, contact from the recorded signals (scan and test strip)
    staged, signals  both
For the chosen setting the truth is added afterwards from 3 new scans: true error over that of the default setting, part of the pixels that lost contact.
Best possible setting: as in `tune_report.py` (left out with --no-best).
With --matched: as reported, signals and matched (test strip matched to the scanner's resonance) instead of the staged versions; writes matched_loop.csv and .txt.
Writes variants_report.csv and variants_report.txt."""
import csv
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

SAME = 1.02
VERSIONS = {"as reported": (False, "simulator"), "staged": (True, "simulator"), "signals": (False, "signals"), "staged, signals": (True, "signals")}
if "--matched" in sys.argv:
    VERSIONS = {"as reported": (False, "simulator"), "signals": (False, "signals"), "matched": (False, "matched")}


def setup(kind, seed):
    from copilot.quality import tune_settings as ts
    from copilot.sim.dilate import dilate_tips
    given = ts.sample(kind, seed)
    ideal = dilate_tips(given["surface"], given["tip"], given["pixel_size_nm"])
    scan = lambda settings, scan_seed: ts.simulated_scan(ideal, settings, pixel_size_nm=given["pixel_size_nm"], loop=given["loop"], noise=given.get("noise"), scan_seed=scan_seed)
    return ts, given, ideal, scan


def contact(task):
    from copilot.quality.tune_variants import contact_alarm, matched_lost, signal_lost
    kind, seed = task
    ts, given, ideal, scan = setup(kind, seed)
    rng, rows = np.random.default_rng((seed, 77)), []
    for i in range(150):
        s = {"Ki": float(2 ** rng.uniform(np.log2(500), np.log2(16000))), "line_rate_hz": float(2 ** rng.uniform(-1, 5)),
             "Kp": float(rng.choice([0.0, rng.uniform(0, 0.5)])), "setpoint_nm": float(rng.choice([5.0, 2 ** rng.uniform(0, np.log2(10))]))}
        d = scan(s, (seed, 40_000 + i))
        strip = lambda x: ts.simulated_scan(ideal[150:250], x, pixel_size_nm=given["pixel_size_nm"], loop=given["loop"], noise=given.get("noise"), scan_seed=(seed, 50_000 + i))
        rows.append((kind, ts.lost_fraction(d), contact_alarm(d["error_trace"], d["error_retrace"], s["setpoint_nm"])["lost"], signal_lost(d, strip, s), matched_lost(d, strip, s, given["loop"].f0_hz)))
    return rows


def loops(task):
    kind, seed, want_best = task
    from copilot.quality import metrics
    from copilot.quality.tune_variants import optimise_variant
    from copilot.sim.afm_sim import pixel_mean
    ts, given, ideal, scan = setup(kind, seed)
    seen = pixel_mean(ideal)

    def true(settings, first, n=3):
        e, lost = [], []
        for i in range(n):
            s = scan(settings, (seed, first + i))
            e.append(metrics.truth(s["height_trace"], s["height_retrace"], seen, pixel_size_nm=given["pixel_size_nm"])["true_err_ideal_lines_nm"])
            lost.append(ts.lost_fraction(s))
        return float(np.mean(e)), float(np.max(lost))

    rows, good, base, start_s = [], [], None, None
    for name, (staged, how) in VERSIONS.items():
        out = optimise_variant(**given, seed=seed, staged=staged, contact=how)
        if base is None:
            base, start_s, target, default = true(out["start"]["settings"], 20_000)[0], out["start"]["s_per_line"], out["target_nm"], out["start"]["settings"]
        bad = dict(given, loop=dataclasses.replace(given["loop"], Ki=max(default["Ki"] / 4, ts.PARAMS["Ki"].low)), line_rate_hz=8 * default["line_rate_hz"])
        for begin, o in (("default", out), ("bad start", optimise_variant(**bad, seed=seed + 1000, staged=staged, contact=how, target_nm=target))):
            b = o["best"]
            e, lost = true(b["settings"], 30_000)
            wrong = [(m["lost"] > ts.MAX_LOST) != (m["lost_true"] > ts.MAX_LOST) for m in o["tried"] if "lost_true" in m]
            rows.append(dict(sample=kind, seed=seed, version=name, start=begin, met=o["met"], scans=len(o["tried"]), **b["settings"], times_faster=start_s / b["s_per_line"],
                             true_error_ratio=e / base, true_lost=lost, wrong_contact=sum(wrong)))
            if o["met"] and e <= SAME * base and lost <= ts.MAX_LOST:
                good.append((b["s_per_line"], e, b["settings"]["line_rate_hz"]))
    top = min(good)[0] if good else start_s
    if want_best and good:
        for hz in min(good)[2] * 2.0 ** np.arange(2.0, 0.1, -0.25):
            hit = False
            for sp in (5.0, 10.0):
                for kp in (0.0, 0.15, 0.3):
                    for ki in 1000.0 * 2.0 ** np.arange(0, 4.01, 0.5):
                        e, lost = true({"Ki": float(ki), "line_rate_hz": float(hz), "Kp": kp, "setpoint_nm": sp}, 10_000, 1)
                        hit |= e <= SAME * base and lost <= ts.MAX_LOST
            if hit:
                top = 1 / hz + 2 * ts.TURNAROUND_S
                break
    for r in rows:
        r["best_times_faster"] = start_s / top
    return rows


if __name__ == "__main__":
    from copilot.quality.tune_settings import SAMPLES
    first, n, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    tasks = [(k, s) for k in SAMPLES for s in range(first, first + n)]
    with ProcessPoolExecutor(7) as pool:
        alarm = [r for x in pool.map(contact, tasks) for r in x]
        rows = [r for x in pool.map(loops, [(*t, "--no-best" not in sys.argv) for t in tasks]) for r in x]
    stem = "matched_loop" if "--matched" in sys.argv else "variants_report"
    with open(out / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    text = [f"Seeds {first}-{first + n - 1}, simulation, {n} surfaces per sample type.", "", "Contact from the recorded signals against the simulator (limit 1 % of the pixels), random settings:"]
    for j, how in ((0, "scan alone"), (1, "scan and test strip"), (2, "scan and matched test strip")):
        text.append(f"  {how}")
        for kind in (*SAMPLES, "all"):
            q = np.array([(t > 0.01, a[j] > 0.01, t > 0.05) for k, t, *a in alarm if kind in (k, "all")])
            text.append(f"  {kind:15s} missed {np.sum(q[:, 0] & ~q[:, 1])} of {q[:, 0].sum()} (of these over 5 % lost: {np.sum(q[:, 2] & ~q[:, 1])}), false alarm {np.sum(~q[:, 0] & q[:, 1])} of {np.sum(~q[:, 0])}")
    text += ["", "Loop, median (range). Faster: times faster than the default. Error: true error over that of the default. Lost: most pixels without contact at the chosen setting."]
    for kind in SAMPLES:
        top = [r["best_times_faster"] for r in rows if r["sample"] == kind]
        text.append(f"\n{kind}: best possible {np.median(top):.2f} ({min(top):.2f}-{max(top):.2f}) times faster")
        for begin in ("default", "bad start"):
            for v in VERSIONS:
                q = [r for r in rows if (r["sample"], r["start"], r["version"]) == (kind, begin, v)]
                m = lambda k, d=2: f"{np.median([r[k] for r in q]):.{d}f} ({min(r[k] for r in q):.{d}f}-{max(r[k] for r in q):.{d}f})"
                text.append(f"  {begin:9s} {v:16s} met {sum(r['met'] for r in q)}/{n} | faster {m('times_faster')} | error {m('true_error_ratio')} | lost over 1 % in {sum(r['true_lost'] > 0.01 for r in q)}, "
                            f"most {max(r['true_lost'] for r in q):.3f} | scans {m('scans', 0)} | Ki {m('Ki', 0)}, Hz {m('line_rate_hz')}, Kp {m('Kp')}, setpoint {m('setpoint_nm', 1)} | wrong contact calls {sum(r['wrong_contact'] for r in q)} of {sum(r['scans'] for r in q)}")
    print("\n".join(text))
    (out / f"{stem}.txt").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")

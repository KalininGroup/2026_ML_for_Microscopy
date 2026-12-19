"""q1: learned settings predictor for the tuning tool (`copilot/quality/tune_net.py`), data, training and the one-time test. Simulation only.

    conda run -n microhack --no-capture-output python scratches/q1_tune_net.py cases               # draw and write the test cases (once, before any result)
    ... q1_tune_net.py gen --until 2026-12-17T14:00 [--workers 10]    # training cases: one start scan + the search's label each (resumable)
    ... q1_tune_net.py train [--out <data>/q1_tune_net/tune_net.pt]   # fit the ensemble; prints a validation table on held-back training cases
    ... q1_tune_net.py test <weights>                                 # ONCE, at the end: test cases, three rows, against the TRUE error

A case: one of the three sample kinds of `tune_settings.sample` (256 x 256 px, own seed), a scanner (Z resonance f0 5-20 kHz, damping
0.05-0.2, stability limit 2 zeta 2 pi f0 = 3.1 to 50 k), a tip radius (x0.5 to x2 of the kind's), a noise level (sensor and vibration
x0.5 to x2) and start settings (Ki x2^-1.5 to x2 of the kind's default, below 70 % of the limit; line rate x2^-1.5 to x2^1.5; Kp 0 in 60 %,
else 0-0.2; setpoint 2.5-7 nm). Label: `optimise()` unchanged, from the start settings, goal = the start scan's error; used only if met.
Training seeds: case numbers from 0 (surface seed 10,000 + number); test: case numbers 0-149 of their own stream (surface seed
500,000 + number). Neither touches the seeds of track Q (1-4, 901-952).

Test (fixed before any result, written into the case file): per case the start scan's true error (mean of 3 new scans) is the goal; for
each row the chosen settings get 3 new scans: true error / goal, lost contact (simulator flag, above MAX_LOST of the pixels in any of the
3 = lost) and times faster = time per line at start / chosen. Rows: search (optimise, 25+ scans), network alone (the start scan only),
network + short search (`search` from the proposal, at most SHORT scans more, same goal as the search).
"""
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np                                                   # noqa: E402

DATA = Path("C:/Users/USER/Documents/Hacknano/HackathonNSF_ext/copilot_data/q1_tune_net")
RES = ROOT / "results/q1_tune_net"
N = 256
N_TEST = 150
SHORT = 6
KINDS = ("silicon", "microstructure", "spikes")
DEFAULT = {"silicon": (1400.0, 2.0), "microstructure": (4000.0, 1.0), "spikes": (4000.0, 3.0)}
TIP = {"silicon": 10.0, "microstructure": 10.0, "spikes": 2.0}
PASS_RULE = ("pass if (a) network + short search: median times faster at least 90 % of the search's, median scans at most half of the "
             "search's, lost-contact share not above the search's; or (b) network alone: log of its median times faster at least 2/3 of "
             "the search's, lost-contact share not above the search's, share with true error above 1.05 at most 5 points above the search's. "
             "Anything else is reported as it is.")


def low_priority():
    os.environ["NUMBA_NUM_THREADS"] = "1"
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)


def draw(number: int, split: str) -> dict:
    rng = np.random.default_rng([4242, 1 if split == "test" else 0, number])
    kind = KINDS[number % 3]
    f0, zeta = 5e3 * 4.0 ** rng.random(), 0.05 * 4.0 ** rng.random()
    lim = 2 * zeta * 2 * math.pi * f0
    ki0, hz0 = DEFAULT[kind]
    ki = float(min(max(ki0 * 2.0 ** rng.uniform(-1.5, 1.0), 500.0), 0.7 * lim))
    return dict(number=number, split=split, kind=kind, seed=(500_000 if split == "test" else 10_000) + number, f0_hz=f0, zeta=zeta,
                tip_radius_nm=TIP[kind] * 2.0 ** rng.uniform(-1, 1), noise_scale=2.0 ** rng.uniform(-1, 1),
                start={"Ki": ki, "line_rate_hz": float(min(max(hz0 * 2.0 ** rng.uniform(-1.5, 1.5), 0.5), 16.0)),
                       "Kp": 0.0 if rng.random() < 0.6 else float(rng.uniform(0, 0.2)), "setpoint_nm": 5.0 * 2.0 ** float(rng.uniform(-1, 0.5))})


def build(case: dict) -> dict:
    """Keyword arguments of `optimise` (start settings in loop / line_rate_hz) and the contact image."""
    import dataclasses
    from copilot.contracts import TipParams
    from copilot.quality import tune_settings as ts
    from copilot.sim.afm_sim import NoiseParams
    from copilot.sim.dilate import dilate_tips
    g = ts.sample(case["kind"], case["seed"], n=N)
    noise = g.get("noise") or NoiseParams()
    s = case["noise_scale"]
    g["noise"] = dataclasses.replace(noise, sensor_pm_rthz=noise.sensor_pm_rthz * s, readout_nm=noise.readout_nm * s,
                                     vibration=tuple((a * s, f, p) for a, f, p in noise.vibration))
    g["tip"] = TipParams(radius_nm=case["tip_radius_nm"])
    st = case["start"]
    g["loop"] = dataclasses.replace(g["loop"], f0_hz=case["f0_hz"], zeta=case["zeta"], Ki=st["Ki"], Kp=st["Kp"], setpoint_nm=st["setpoint_nm"])
    g["line_rate_hz"] = st["line_rate_hz"]
    return g, dilate_tips(np.asarray(g["surface"], float), g["tip"], g["pixel_size_nm"])


def start_scan(case, g, ideal):
    from copilot.quality import tune_settings as ts
    return ts.simulated_scan(ideal, case["start"], pixel_size_nm=g["pixel_size_nm"], loop=g["loop"], noise=g["noise"], scan_seed=(case["seed"], 0))


def gen_job(case: dict) -> dict:
    from copilot.quality import tune_net as tn, tune_settings as ts
    t0 = time.time()
    g, ideal = build(case)
    s0 = start_scan(case, g, ideal)
    out = dict(case=case, lost0=ts.lost_fraction(s0))
    if out["lost0"] > ts.MAX_LOST:
        return dict(out, skip="start loses contact")
    x = tn.features(s0, case["start"], pixel_size_nm=g["pixel_size_nm"], f0_hz=case["f0_hz"], zeta=case["zeta"])
    try:
        r = ts.optimise(**g, seed=case["seed"])
    except ValueError as e:
        return dict(out, skip=str(e))
    b = r["best"]
    return dict(out, x=[None if not np.isfinite(v) else float(v) for v in x], met=r["met"], best=b["settings"], scans=len(r["tried"]),
                times_faster=r["start"]["s_per_line"] / b["s_per_line"], target_nm=r["target_nm"],
                y=tn.targets(case["start"], b["settings"], case["f0_hz"], case["zeta"]).tolist() if r["met"] else None, s=time.time() - t0)


def gen(until: datetime, workers: int):
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "train_cases.jsonl"
    done = set()
    if path.is_file():
        done = {json.loads(line)["case"]["number"] for line in path.open()}
    print(f"{len(done)} cases already done", flush=True)
    nxt, t0, n = 0, time.time(), 0
    with ProcessPoolExecutor(workers, initializer=low_priority) as ex, path.open("a") as f:
        running = set()
        while True:
            while len(running) < 2 * workers and datetime.now() < until:
                while nxt in done:
                    nxt += 1
                running.add(ex.submit(gen_job, draw(nxt, "train")))
                nxt += 1
            if not running:
                break
            fin, running = wait(running, return_when=FIRST_COMPLETED)
            for fu in fin:
                try:
                    f.write(json.dumps(fu.result()) + "\n")
                except Exception as e:                                   # noqa: BLE001
                    print("job failed:", repr(e), flush=True)
                    continue
                f.flush()
                n += 1
                if n % 100 == 0:
                    print(f"{datetime.now():%H:%M:%S} {n} new cases, {n / (time.time() - t0) * 3600:.0f} per hour", flush=True)
    print("finished", flush=True)


def load_train():
    rows = [json.loads(line) for line in (DATA / "train_cases.jsonl").open()]
    use = [r for r in rows if r.get("y") is not None]
    print(f"{len(rows)} cases, {len(use)} with a label (met); skipped: "
          f"{sum('skip' in r for r in rows)} (start lost {sum(r.get('skip') == 'start loses contact' for r in rows)}), not met {sum(r.get('met') is False for r in rows)}")
    X = np.array([[np.nan if v is None else v for v in r["x"]] for r in use], np.float32)
    return use, X, np.array([r["y"] for r in use], np.float32)


def train(out: Path):
    from copilot.quality.tune_net import OUTPUTS, TuneNet
    use, X, Y = load_train()
    val = np.array([r["case"]["number"] % 10 == 0 for r in use])
    net = TuneNet().fit(X[~val], Y[~val])
    P = net.predict(X[val])
    kinds = np.array([r["case"]["kind"] for r in use])[val]
    print(f"validation on {val.sum()} held-back training cases (labels, not truth): mean abs error per output")
    for k in KINDS + ("all",):
        m = np.ones(len(P), bool) if k == "all" else kinds == k
        base = np.abs(Y[val][m] - Y[~val].mean(0)).mean(0)                # constant answer
        print(f"  {k:15s} n {m.sum():4d} " + "  ".join(f"{o} {e:.2f} (const {b:.2f})" for o, e, b in zip(OUTPUTS, np.abs(P[m] - Y[val][m]).mean(0), base)))
    net = TuneNet().fit(X, Y)                                             # final: all cases
    out.parent.mkdir(parents=True, exist_ok=True)
    net.save(out)
    print(f"saved {out}")


def test_job(job):
    case, weights = job
    from copilot.quality import metrics, tune_settings as ts
    from copilot.quality.score import quality_score
    from copilot.quality.tune_net import TuneNet
    from copilot.sim.afm_sim import pixel_mean
    g, ideal = build(case)
    px, seen = g["pixel_size_nm"], pixel_mean(ideal)
    s0 = start_scan(case, g, ideal)
    if ts.lost_fraction(s0) > ts.MAX_LOST:
        return dict(case=case, skip="start loses contact")
    scan = lambda st, sd: ts.simulated_scan(ideal, st, pixel_size_nm=px, loop=g["loop"], noise=g["noise"], scan_seed=sd)  # noqa: E731

    def truth(st, base):
        e, lost = [], []
        for i in range(3):
            s = scan(st, (case["seed"], base + i))
            e.append(float(metrics.truth(s["height_trace"], s["height_retrace"], seen, pixel_size_nm=px)["true_err_ideal_lines_nm"]))
            lost.append(ts.lost_fraction(s))
        return float(np.mean(e)), float(max(lost))

    def measure(st, number):
        s = scan(st, (case["seed"], 700 + number))
        q = quality_score(s["height_trace"], s["height_retrace"], s["error_trace"], s["error_retrace"], pixel_size_nm=px)
        return {"error_nm": float(q["within_error_nm"]), "s_per_line": 1 / st["line_rate_hz"] + 2 * ts.TURNAROUND_S, "lost": ts.lost_fraction(s)}

    spl = lambda st: 1 / st["line_rate_hz"] + 2 * ts.TURNAROUND_S                                                           # noqa: E731
    goal, _ = truth(case["start"], 20_000)
    full = ts.optimise(**g, seed=case["seed"])
    prop = TuneNet.load(weights).propose(s0, case["start"], pixel_size_nm=px, f0_hz=case["f0_hz"], zeta=case["zeta"])
    short = ts.search(measure, prop, target_nm=full["target_nm"], max_scans=SHORT)
    rows = {}
    rej = lambda out: sum(m["rejected"] for m in out["tried"])                                                            # noqa: E731
    for name, st, scans, rejected in (("search", full["best"]["settings"], len(full["tried"]), rej(full)), ("network alone", prop, 1, 0),
                                      ("network + short search", short["best"]["settings"], 1 + len(short["tried"]), rej(short))):
        e, lost = truth(st, 30_000)
        rows[name] = dict(settings=st, scans=scans, rejected_scans=rejected, times_faster=spl(case["start"]) / spl(st), error_ratio=e / goal,
                          lost=lost > ts.MAX_LOST)
    return dict(case=case, goal_nm=goal, met=full["met"], rows=rows)


def test(weights: str, workers: int):
    from concurrent.futures import ProcessPoolExecutor
    spec = json.loads((RES / "test_cases.json").read_text())
    with ProcessPoolExecutor(workers, initializer=low_priority) as ex:
        res = list(ex.map(test_job, [(c, weights) for c in spec["cases"]]))
    ok = [r for r in res if "rows" in r]
    lines = [f"q1 test, simulation: {len(ok)} of {len(res)} test cases (skipped: start loses contact {len(res) - len(ok)}). Weights {weights}.",
             "Times faster: time per line at the start settings / chosen. Error: TRUE error of the chosen settings / TRUE error at the start "
             "(3 new scans each). Lost: contact lost (simulator flag) in any of 3 scans."]
    summ = {}
    for kind in KINDS + ("all",):
        q = [r for r in ok if kind in ("all", r["case"]["kind"])]
        lines.append(f"\n{kind} (n {len(q)})")
        for name in ("search", "network alone", "network + short search"):
            v = [r["rows"][name] for r in q]
            tf = np.array([x["times_faster"] for x in v]); er = np.array([x["error_ratio"] for x in v]); lo = np.array([x["lost"] for x in v])
            sc = np.array([x["scans"] for x in v])
            rj = np.array([x["rejected_scans"] for x in v]); hz20 = np.mean([x["settings"]["line_rate_hz"] > 20 for x in v])
            good = (~lo) & (er <= 1.05)
            d = dict(median_faster=float(np.median(tf)), median_faster_kept=float(np.median(np.where(good, tf, 1.0))), median_error=float(np.median(er)),
                     above_105=float((er > 1.05).mean()), lost=float(lo.mean()), median_scans=float(np.median(sc)), mean_scans=float(sc.mean()),
                     rejected_share=float(rj.sum() / max(sc.sum(), 1)), above_20hz=float(hz20))
            summ[(kind, name)] = d
            lines.append(f"  {name:24s} faster {d['median_faster']:.2f} (failures as 1: {d['median_faster_kept']:.2f}) | error {d['median_error']:.2f}, "
                         f"above 1.05 in {d['above_105']:.0%} | lost {d['lost']:.0%} | scans median {d['median_scans']:.0f}, mean {d['mean_scans']:.1f}, "
                         f"rejected {d['rejected_share']:.0%} of them | above 20 Hz {d['above_20hz']:.0%}")
        if kind == "all":
            lo_f0 = [r for r in q if r["case"]["f0_hz"] < 10e3]
            for part, qq in (("f0 below 10 kHz", lo_f0), ("f0 10 kHz and above", [r for r in q if r["case"]["f0_hz"] >= 10e3])):
                v = [r["rows"]["search"] for r in qq]
                lines.append(f"  search, {part} (n {len(qq)}): rejected {sum(x['rejected_scans'] for x in v) / max(sum(x['scans'] for x in v), 1):.0%} of its scans")
    s, a, b = (summ[("all", n)] for n in ("search", "network alone", "network + short search"))
    pa = b["median_faster"] >= 0.9 * s["median_faster"] and b["median_scans"] <= s["median_scans"] / 2 and b["lost"] <= s["lost"]
    pb = (math.log(max(a["median_faster"], 1e-9)) >= 2 / 3 * math.log(s["median_faster"]) and a["lost"] <= s["lost"]
          and a["above_105"] <= s["above_105"] + 0.05)
    lines += ["", PASS_RULE, f"(a) network + short search: {'PASS' if pa else 'no'}; (b) network alone: {'PASS' if pb else 'no'}"]
    print("\n".join(lines))
    (RES / "test_result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RES / "test_result.json").write_text(json.dumps({"weights": weights, "pass_a": pa, "pass_b": pb, "cases": res}, indent=1))


if __name__ == "__main__":
    arg = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default            # noqa: E731
    workers = int(arg("--workers", 10))
    if "cases" in sys.argv:
        RES.mkdir(parents=True, exist_ok=True)
        path = RES / "test_cases.json"
        assert not path.exists(), "test cases are drawn once"
        path.write_text(json.dumps({"drawn": datetime.now().isoformat(timespec="seconds"), "rule": PASS_RULE, "short_search_scans": SHORT,
                                    "cases": [draw(i, "test") for i in range(N_TEST)]}, indent=1))
        print(f"wrote {path}")
    elif "gen" in sys.argv:
        gen(datetime.fromisoformat(arg("--until", "2026-12-17T14:00")), workers)
    elif "train" in sys.argv:
        train(Path(arg("--out", str(DATA / "tune_net.pt"))))
    elif "test" in sys.argv:
        test(arg("test", None), workers)
    elif "smoke" in sys.argv:
        r = gen_job(draw(0, "train"))
        print({k: v for k, v in r.items() if k != "x"})
        r = gen_job(draw(1, "train"))
        print({k: v for k, v in r.items() if k != "x"})
        print("all checks passed")

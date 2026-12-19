"""Stress test of the frozen 2.10 correction. SIMULATION ONLY.   usage:  stress.py dev | stress.py freeze | stress.py final
Calibration runs are simulated on the CHANGED instrument (3 runs, recipe V3, same draws as swarm210)."""
import csv, hashlib, json, os, sys, time
import numpy as np
from multiprocessing import Pool
from core import *
from sim import Break, StressSim

T1 = dict(k_alpha=1, k_G=1); R1 = dict(loss=1); M1 = dict(room_amp=0.5, room_trend=0.5, room_period=(1200., 2400.))
W1 = dict(warm_rest=1800.); D1 = dict(n_frame=20)
L1 = dict(lag_sensors=(0,), lag_tau=20.0); X1 = dict(xt_sensors=(0, 1), xt_k=0.02)
CASES = [
    Break("C0 control"),
    Break("T1 temperature-dependent (realistic)", k_alpha=1, k_G=1), Break("T2 temperature-dependent (strong)", k_alpha=3, k_G=3),
    Break("R1 radiation+convection (realistic)", loss=1), Break("R2 radiation+convection (strong)", loss=3),
    Break("M1 room drift (realistic)", **M1),
    Break("M2 room drift (strong)", room_amp=1.5, room_trend=2.0, room_period=(600., 3600.)),
    Break("W1 warm start, 30 min rest", warm_rest=1800.), Break("W2 warm start, 10 min rest", warm_rest=600.),
    Break("D1 1D frame (20 cells)", n_frame=20), Break("D2 1D frame + holder (20+12 cells)", n_frame=20, n_holder=12),
    Break("L1c sensor lag S1 20 s, in calibration", **L1), Break("L1a sensor lag S1 20 s, after calibration", sensor_scope="test", **L1),
    Break("L2c sensor lag all 60 s, in calibration", lag_sensors=(0, 1, 2, 3), lag_tau=60.0),
    Break("L2a sensor lag all 60 s, after calibration", lag_sensors=(0, 1, 2, 3), lag_tau=60.0, sensor_scope="test"),
    Break("X1c heater pick-up S1,S2 0.02 K/W, in calibration", **X1), Break("X1a heater pick-up S1,S2 0.02 K/W, after calibration", sensor_scope="test", **X1),
    Break("X2c heater pick-up all 0.06 K/W, in calibration", xt_sensors=(0, 1, 2, 3), xt_k=0.06),
    Break("X2a heater pick-up all 0.06 K/W, after calibration", xt_sensors=(0, 1, 2, 3), xt_k=0.06, sensor_scope="test"),
    Break("O1a constant offset S1 +2 K, S3 -1 K, after calibration", off_sensors=(0, 2), off_value=(2.0, -1.0), sensor_scope="test"),
    Break("A1 all physics together (realistic)", **T1, **R1, **M1, **W1, **D1),
    Break("A2 all physics + sensor faults after calibration", sensor_scope="test", **T1, **R1, **M1, **W1, **D1,
          lag_sensors=(0,), lag_tau=20.0, xt_sensors=(0, 1), xt_k=0.02),
    # ---- dose series (Amendment 1): same words, to find where it breaks; not part of the 22 planned cases
    Break("Z1a dose: sensor lag S1 5 s, after calibration", lag_sensors=(0,), lag_tau=5.0, sensor_scope="test"),
    Break("Z2a dose: sensor lag S1 10 s, after calibration", lag_sensors=(0,), lag_tau=10.0, sensor_scope="test"),
    Break("Z3a dose: sensor lag S1 40 s, after calibration", lag_sensors=(0,), lag_tau=40.0, sensor_scope="test"),
    Break("Z4 dose: room drift +-1.0 K and 1 K/h", room_amp=1.0, room_trend=1.0, room_period=(900., 3000.)),
    Break("Z5 dose: room drift +-3.0 K and 4 K/h", room_amp=3.0, room_trend=4.0, room_period=(600., 3600.)),
    Break("Z6 dose: warm start, 2 min rest", warm_rest=120.),
    Break("Z7 dose: temperature dependence x6", k_alpha=6, k_G=6),
    Break("Z8 dose: radiation+convection x10 areas", loss=10),
    Break("Z9a dose: heater pick-up all 0.2 K/W, after calibration", xt_sensors=(0, 1, 2, 3), xt_k=0.2, sensor_scope="test"),
]
TP, _, _ = raster(64, SCAN_S)


def run_task(args):
    seed, wid, ci = args
    brk = CASES[ci]
    rng = np.random.default_rng([seed, wid])
    p, extra = make_world(rng)
    sim = StressSim(brk, [seed, wid, ci])
    cal = calibration_v3(p, rng, sim)
    q = remount(p, rng)
    model = Linear(f_bank, cal["V3"], CFG)
    cal_dur = sum(r["dur"] for r in cal["V3"])
    rows = []
    rx = np.random.default_rng([seed, wid, 5000])        # noise of the re-visits taken after the 10 min wait (same in every case)
    for j, T in enumerate(tests_temperature(q, rng, sim)):
        for r in score_world(T, model, TP, extra_arms=True, rng_extra=rx):
            rows.append(dict(case=brk.name, world=wid, extra=int(extra), prog=j, twostep=T["twostep"], cal_dur=cal_dur, **r))
    return rows


def run(seed, nworld, out, cases=None):
    tasks = [(seed, w, ci) for ci in (range(len(CASES)) if cases is None else cases) for w in range(nworld)]
    t0 = time.time(); rows = []
    with Pool(2) as pool:
        for n, r in enumerate(pool.imap(run_task, tasks, chunksize=1)):
            rows += r
            if n % 40 == 39: print(f"{n + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    with open(out, "w", newline="") as f:
        c = csv.DictWriter(f, rows[0].keys()); c.writeheader(); c.writerows(rows)
    print("wrote", out, len(rows), "rows,", f"{time.time() - t0:.0f} s")


FILES = ["PLAN.md", "sim.py", "core.py", "stress.py", "analyze.py", "twin.py", "worlds.py", "estimators.py"]
def digest():
    h = hashlib.sha256()
    for f in FILES: h.update(open(f, "rb").read())
    return h.hexdigest()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dev":
        run(424242, int(sys.argv[2]) if len(sys.argv) > 2 else 12, "results/dev_cases.csv")
    elif mode == "freeze":
        open("FREEZE.txt", "w").write(digest() + "\n"); print(digest())
    elif mode == "final":
        h = open("FREEZE.txt").read().split()[0]
        assert h == digest(), "files changed after the freeze"
        assert not os.path.exists("results/final_cases.csv"), "the final test was already run"
        run(int(h[:12], 16), 40, "results/final_cases.csv")

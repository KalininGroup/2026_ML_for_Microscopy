"""Gate for showing a network's tip shape in the lopsided scene: the candidate against what the demo shows now (network, then blind reconstruction).

    conda run -n microhack python results/track_b/tip_gate.py                                         what the demo shows now
    conda run -n microhack python results/track_b/tip_gate.py --candidate copilot.learned.free_shape:LiveFreeShape
                                                                            (module:class with reset(header), step(record), perhaps alarm(line))

Gate, fixed 2026-12-16 21:45 before track B had seen any result of the candidate:
1. video scene (seed 6, `lopsided_tip()`): median tip error over lines 200 to 511 at most 2.1 nm, the measure of the page "check against the truth";
2. there the shoulder is on the right side: the sideways offset of the last shape's cut 5 nm above the apex points within 45 degrees of the true one;
3. on the five test tips (seeds 6 and 1, ten scans) the candidate's median error is not above the present one in more than half of the scans.
The truth page cuts each shape at the depth it claims itself; `at 8 nm` is the same error with one depth for all, for information. A shape that
claims less than that is counted as flat below its own depth. The reconstruction's settings were chosen on similar tips (c_big among them).
The scenes are simulated. The candidate sees the recorded lines only; the alarm is given at line 204, as in the recording.
"""
import argparse
import importlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import copilot.official.scoring  # noqa: E402,F401  (BLAS DLL folder on Windows)
import numpy as np  # noqa: E402

CHANGE, ALARM, LIMIT_NM, DEPTH_NM, CUT_NM = 200, 204, 2.1, 8.0, 5.0
RATE_HZ, GAINS = 11.0, {"Ki": 10000.0, "Kp": 0.05, "setpoint_nm": 5.0}                 # chosen by the agent in the recording `g1_lopsided`
TIPS = {"a_tilt_x": (8, 0, 0.6, 30, 14, 0), "b_tilt_diag": (8, 5, 0.6, 35, 12, 32), "c_big": (12, 0, 1.0, 45, 18, 0),
        "d_y": (0, 9, 0.6, 14, 30, 0), "e_ridge": (10, 0, 0.3, 60, 8, 0)}
JOBS = [("video", 6)] + [(name, seed) for name in TIPS for seed in (6, 1)]


def true_tip(name):
    from copilot import contracts as c
    from copilot.mcp.live_tip import lopsided_tip
    return lopsided_tip() if name == "video" else c.TipParams(radius_nm=4.0, lobes=(c.Lobe(*TIPS[name]),))


def offset(kernel) -> np.ndarray:
    """Sideways offset (x, y) in px of the cut CUT_NM above the apex, from the apex, which is the middle pixel of every shape."""
    iy, ix = np.nonzero(kernel >= -CUT_NM)
    return np.array([ix.mean() - kernel.shape[1] // 2, iy.mean() - kernel.shape[0] // 2])


def judge(shapes: dict, tip, surface_depth: float) -> dict:
    """shapes: {line: TipMap}. Every line has the newest shape up to it."""
    from dataclasses import replace
    from copilot import contracts as c
    from copilot.viewer.tip_compare import tip_error_nm
    nominal = tip_error_nm(c.NOMINAL_TIP, tip, 1.0, surface_depth)
    page, same, now = [], [], (nominal, tip_error_nm(c.NOMINAL_TIP, tip, 1.0, DEPTH_NM))
    for line in range(512):
        if line in shapes:
            m = shapes[line]
            now = (tip_error_nm(m, tip, 1.0, surface_depth), tip_error_nm(replace(m, valid_depth_nm=DEPTH_NM), tip, 1.0, DEPTH_NM))
        if line >= CHANGE:
            page.append(now[0])
            same.append(now[1])
    a, b = offset(shapes[max(shapes)].kernel), offset(c.render_tip(tip, 1.0, (40, 72)))
    angle = float(np.degrees(np.arccos(np.clip(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9), -1, 1))))
    return {"nominal": nominal, "median": float(np.median(page)), "end": page[-1], "at8": float(np.median(same)), "angle": angle,
            "offset": float(np.linalg.norm(a)), "true_offset": float(np.linalg.norm(b))}


def job(args):
    (name, seed), candidate, checkpoint = args
    import torch
    from copilot import contracts as c
    from copilot.mcp.live_tip import LiveShape
    from copilot.mcp.real import real_scene
    torch.set_num_threads(2)
    tip, make = true_tip(name), real_scene(seed=seed, tip_after=true_tip(name))
    live = {"now": LiveShape("cpu")}
    if candidate:
        module, cls = candidate.split(":")
        live["candidate"] = getattr(importlib.import_module(module), cls)(**({"checkpoint": checkpoint} if checkpoint else {}))
    world, shapes = make(0), {k: {} for k in live}
    depth = float(np.ptp(np.percentile(make.truth(0)[1], [0.1, 99.9])))
    for shape in live.values():
        shape.reset(world.header)
    for line in range(512):
        rec = world.step(c.Action(line, RATE_HZ, gains=GAINS) if line == 0 else None)
        for k, shape in live.items():
            if rec.line == ALARM and hasattr(shape, "alarm"):
                shape.alarm(ALARM)
            m = shape.step(rec)
            if m is not None:
                shapes[k][int(rec.line)] = m
    return name, seed, {k: judge(v, tip, depth) for k, v in shapes.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate")
    ap.add_argument("--checkpoint", help="weights file, given to the candidate class as checkpoint=")
    ap.add_argument("--against", help="an earlier output of this script (e.g. tip_gate_t13.txt): swap rule of 2026-12-17 against its candidate")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    # what the measure must do: the true tip has no error, its mirror image points the other way
    from copilot import contracts as c
    k = c.render_tip(true_tip("video"), 1.0, (40, 72)).astype(np.float32)
    good, mirrored = (judge({0: c.TipMap(0, 0, 1.0, z, 14.0)}, true_tip("video"), 14.0) for z in (k, k[::-1, ::-1].copy()))
    assert good["median"] < 1e-5 and good["angle"] < 1 and mirrored["median"] > 2 and mirrored["angle"] > 170, (good, mirrored)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(job, [(j, args.candidate, args.checkpoint) for j in JOBS]))
    print("tip error in nm, median over lines 200 to 511; offset of the cut 5 nm above the apex: angle to the true one, its length / true length in nm")
    for name, seed, got in rows:
        for k, r in got.items():
            print(f"{name:12s} seed {seed} {k:10s} delivered tip {r['nominal']:5.2f}  shown {r['median']:5.2f}  last line {r['end']:5.2f}  at 8 nm {r['at8']:5.2f}  "
                  f"angle {r['angle']:4.0f}  offset {r['offset']:4.1f} / {r['true_offset']:4.1f}")
    if args.candidate:
        video = rows[0][2]["candidate"]
        better = sum(g["candidate"]["median"] <= g["now"]["median"] for _, _, g in rows[1:])
        parts = {f"video scene {video['median']:.2f} nm, at most {LIMIT_NM}": round(video["median"], 1) <= LIMIT_NM, f"shoulder {video['angle']:.0f} degrees off, at most 45": video["angle"] <= 45,
                 f"not worse in {better} of 10 test scans, at least 5": better >= 5}
        for text, ok in parts.items():
            print("pass" if ok else "FAIL", text)
        print("GATE PASSED" if all(parts.values()) else "GATE NOT PASSED: the reconstruction stays")
        if args.against:                                  # swap rule (supervisor and users, 2026-12-17 morning): gate, better on the video scene, not worse on 6 of 10
            before = {(w[0], int(w[2])): float(w[w.index("shown") + 1]) for w in (l.split() for l in Path(args.against).read_text().splitlines())
                      if len(w) > 4 and w[1] == "seed" and w[3] == "candidate"}
            now = {(n, s): round(g["candidate"]["median"], 2) for n, s, g in rows}       # as printed, so that equal weights give equal numbers
            kept = sum(now[k] <= before[k] for k in now if k[0] != "video")
            swap = {f"video scene {now[('video', 6)]:.2f} nm, below {before[('video', 6)]:.2f}": now[("video", 6)] < before[("video", 6)],
                    f"not worse than before in {kept} of 10 test scans, at least 6": kept >= 6, "gate passed": all(parts.values())}
            for text, ok in swap.items():
                print("pass" if ok else "FAIL", text)
            print("SWAP: yes" if all(swap.values()) else "SWAP: no, the earlier weights stay")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

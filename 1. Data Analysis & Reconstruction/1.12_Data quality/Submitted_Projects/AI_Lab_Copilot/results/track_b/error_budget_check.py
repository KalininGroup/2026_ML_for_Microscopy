"""Are the three values of the error budget right? Estimates of the running demo chain against the truth, in simulation.

    conda run -n microhack python results/track_b/error_budget_check.py 600 624 > results/track_b/error_budget_600_623.txt

Estimates, from the last quality record of a whole scan (lines since the last tip event, nm rms, line means removed): tip =
`tip_error_nm` (estimated tip against the fresh one on 12 other surfaces of the same class), lag = `tracking_nm`, noise = `line_noise_nm`
(`copilot.mcp.budget`; the score's own `noise_nm` also counts what the lag leaves at edges).
Truth, on the same lines: tip = contact image with the true tip minus that with the fresh tip; lag = the same scan repeated with the
same speed profile and no noise, minus what a perfect loop records; noise = recorded minus that repeat. Mean square over both passes.
Cases: the demo as it is with a double, a blunt and an unchanged tip; then, with the unchanged tip, one cause changed at a time: 9 Hz
instead of 3 Hz (more lag), sensor noise 20 times as high (10 pm/sqrt(Hz)). A value must follow its own cause and leave the others alone.
"""
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from copilot import contracts as c
CASES, CHANGE, N = ("double tip", "blunt tip", "fresh tip", "fresh tip, 9 Hz", "fresh tip, 20x noise"), 200, 512


def job(a):
    case, seed = a
    from copilot.mcp.real import double_tip, real_parts, spike_surface, _SCENE
    from copilot.mcp.runner import run_session
    from copilot.samples.scan import sample_world
    from copilot.sim.afm_sim import NOISE_OFF, NoiseParams, pixel_mean
    from copilot.sim.dilate import dilate_tips
    from copilot.viewer.scan_view import ScanView
    s = spike_surface((N, N), 1.0, seed, _SCENE)
    new = {"double tip": double_tip(seed), "blunt tip": c.TipParams(radius_nm=15.0)}.get(case, c.NOMINAL_TIP)
    tips = [c.NOMINAL_TIP] * CHANGE + [new] * (N - CHANGE)
    noise = NoiseParams()
    if case.endswith("noise"): noise = replace(noise, sensor_pm_rthz=20 * noise.sensor_pm_rthz)
    kw = dict(pixel_size_nm=1.0, line_rate_hz=9.0 if "9 Hz" in case else 3.0, scan_seed=seed)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        run_session(tmp, lambda _: sample_world(s, tips, noise=noise, **kw), *real_parts(), blind=True, hold_s=0.0, speedup=None)
        v = ScanView.from_log(Path(tmp) / "scan_000.jsonl")
    q = v.quality[-1].parts
    quiet = sample_world(s, tips, noise=NOISE_OFF, **kw)
    clean = [quiet.step(act) for act in v.actions]
    part = slice(q["first_line"], N), slice(8, -8)
    flat = lambda z: z[part] - z[part].mean(axis=1, keepdims=True)
    rms = lambda *z: float(np.sqrt(np.mean([np.mean(flat(x) ** 2) for x in z])))
    ideal, t, r = pixel_mean(quiet.ideal), np.stack([x.height_trace for x in clean]), np.stack([x.height_retrace for x in clean])
    true = (rms(quiet.ideal - dilate_tips(s, c.NOMINAL_TIP, 1.0)), rms(t - ideal, r - ideal), rms(v.height_trace - t, v.height_retrace - r))
    return case, seed, (q["tip_error_nm"], q["tracking_nm"], q["line_noise_nm"]), true


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(8) as p: rows = list(p.map(job, [(k, s) for k in CASES for s in range(a, b)]))
    q = lambda x: "{1:.2f} [{0:.2f}, {2:.2f}]".format(*np.percentile(x, [25, 50, 75])) if len(x) else "-"
    print(f"seeds {a}-{b - 1}, nm rms, median [quartiles]: estimate | truth | largest difference")
    for k in CASES:
        z = [r for r in rows if r[0] == k]
        print(f"{k}, {len(z)} scans")
        for j, name in enumerate(("tip", "lag", "noise")):
            got = [(r[2][j], r[3][j]) for r in z if r[2][j] is not None]
            e, t = np.array(got).reshape(-1, 2).T
            print(f"  {name:6s}{q(e)} | {q(t)} | {np.abs(e - t).max() if e.size else np.nan:.2f}" + (f"   (no estimate in {len(z) - len(got)})" if len(got) < len(z) else ""))

"""Are the noise and the lag value of the score right one by one? And what makes the tip value read low? Simulation.
conda run -n microhack python results/track_q/noise_lag_truth.py

Truth, rms in nm of one pass with each line's mean removed (mean square over both passes): noise = scan minus the noise-free scan of
the same surface; lag = noise-free scan minus the contact image averaged over each pixel. Question from track B (2026-12-16), whose
own table is `results/track_b/error_budget_600_623.txt`."""
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

rms = lambda *d: float(np.sqrt(np.mean([np.mean((x - x.mean(axis=1, keepdims=True)) ** 2) for x in d])))
CASES = [("silicon", ki, hz, k) for ki, hz in ((1400.0, 2.0), (4000.0, 2.0), (1400.0, 0.5)) for k in (0.25, 1.0, 4.0)]
CASES += [(s, 4000.0, 1.0, k) for s in ("microstructure", "spikes") for k in (1.0, 4.0, 20.0)]
CASES += [("spikes", 4000.0, hz, 1.0) for hz in (3.0, 9.0)]


def noise_job(task):
    (kind, ki, hz, k), seed = task
    from copilot.contracts import TipParams
    from copilot.mcp.real import spike_surface
    from copilot.quality.score import quality_score
    from copilot.samples.microstructure import microstructure_surface
    from copilot.samples.silicon import SILICON_NOISE, silicon_surface
    from copilot.sim.afm_sim import LoopParams, NoiseParams, pixel_mean, scan_image
    from copilot.sim.dilate import dilate_tips

    shape, px, noise, radius = (400, 400), 2.0, NoiseParams(), 10.0
    if kind == "silicon":
        surface, noise = silicon_surface(shape, px, seed), SILICON_NOISE
    elif kind == "microstructure":
        surface = microstructure_surface(shape, px, seed, "mixed")
    else:
        surface, px, radius = spike_surface(shape, 1.0, seed, 1), 1.0, 2.0
    ideal = dilate_tips(surface, TipParams(radius_nm=radius), px)
    noise = dataclasses.replace(noise, sensor_pm_rthz=k * noise.sensor_pm_rthz)
    quiet = NoiseParams(sensor_pm_rthz=0.0, readout_nm=0.0, vibration=(), drift_nm_s=0.0, flicker_nm=0.0)
    s, q = (scan_image(ideal, pixel_size_nm=px, line_rate_hz=hz, loop=LoopParams(Ki=ki), noise=n, scan_seed=seed) for n in (noise, quiet))
    names = ("height_trace", "height_retrace", "error_trace", "error_retrace")
    e, seen, c = quality_score(*(s[n] for n in names), pixel_size_nm=px), pixel_mean(ideal), slice(8, -8)
    noise_true = rms(*(s[n][:, c] - q[n][:, c] for n in names[:2]))
    lag_true = rms(*(q[n][:, c] - seen[:, c] for n in names[:2]))
    both = rms(*(s[n][:, c] - seen[:, c] for n in names[:2]))
    return task[0], (e["noise_nm"], noise_true, e["tracking_nm"], lag_true, e["within_error_nm"], both)


def tip_job(seed):
    """True tip, so only the choice of the reference surfaces is tested: 2 and 12 references against the scanned surface itself."""
    from copilot.contracts import NOMINAL_TIP, TipParams
    from copilot.mcp.real import spike_surface
    from copilot.quality.score import tip_part
    worn = TipParams(radius_nm=15.0)
    own = tip_part(worn, [spike_surface((512, 512), 1.0, seed, 1)], 1.0, NOMINAL_TIP)
    refs = [spike_surface((256, 256), 1.0, k, 2) for k in range(1, 13)]
    two, twelve = (tip_part(worn, refs[:n], 1.0, NOMINAL_TIP) for n in (2, 12))
    return [x["tip_error_nm"] for x in (own, two, twelve)] + [x["tip"] for x in (own, two, twelve)]


if __name__ == "__main__":
    seeds = range(701, 709)
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(noise_job, [(k, s) for k in CASES for s in seeds]))
        tips = np.array(list(pool.map(tip_job, seeds)))
    print(f"medians over {len(seeds)} seeds, nm: estimated / true; lag larger than noise in n scans by estimate / by truth")
    for case in CASES:
        v = np.array([r for k, r in rows if k == case])
        m = np.median(v, axis=0)
        print(f"{case[0]:15s} Ki {case[1]:5g} {case[2]:3g} Hz noise x{case[3]:<4g} noise {m[0]:.3f} / {m[1]:.3f}  lag {m[2]:.3f} / {m[3]:.3f}  together "
              f"{m[4]:.3f} / {m[5]:.3f}  lag larger {int((v[:, 2] > v[:, 0]).sum())} / {int((v[:, 3] > v[:, 1]).sum())}")
    m = np.median(tips, axis=0)
    print(f"tip value with the true tip, 2 -> 15 nm, spikes: on the scanned surface {m[0]:.2f} nm, 2 references {m[1]:.2f}, 12 references {m[2]:.2f}; "
          f"grade {m[3]:.3f}, {m[4]:.3f}, {m[5]:.3f}")

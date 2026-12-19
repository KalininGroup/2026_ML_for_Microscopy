"""Counterfactual repeat scans of the original 40-node AFM twin.

Public API: run(software, out, heartbeat=None). The supervisor passes the
original replay/software directory and a fresh destination. No random draws,
instrument access, network, parameter fitting, or changes to earlier sources.
"""

import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                  "BLIS_NUM_THREADS"):
        os.environ[_name] = "1"

import numpy as np

MAX_WAIT = 3600
LEVELS = (0.2, 1.0, 2.0)
PRIMARY = 1.
PITCH = 16.
EPS_NM = 1.e-8
CHANNELS = ("SW", "SE", "NW", "NE")
SOURCES = {
    "physics.py": "b66611555451791438435b9296057d39589304064bbcb4d626d7bb6471269b27",
    "raster.py": "5302ae93ae4405328bb4068918abb4eef9fbcd99162fbd18918800368df08b74",
    "inputs/standard/A.csv": "dcb9f958feb3942ea01d60fe5e85108885a5ee78cafb42c19ab747143c88dd25",
    "inputs/standard/B.csv": "ed8b7682ce7be74bdd15db03b4a5c4b1b64e61de064314e0c8b62271f2816e59",
    "inputs/standard/raster.csv": "afb56f6295ec29d35a68315d6cee369b0bc8865232159ce0b7d37acd8a427fc3",
    "inputs/standard/surface.npy": "3091aa2eb6802b3f0a51e9828f9a633d8503cdf2dc3755e305b5baa9031c3604",
}
REPLAY_SHA = "15b680498465eb370ce2fdeed367ed1ea3641319bbc0a4d82560000524642e79"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    _require(path.is_file() and not path.is_symlink(), "Expected regular file: "+path.name)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(sw):
    """Load pinned originals, leaving both their source and the caller's paths intact."""
    for name, digest in SOURCES.items():
        _require(_sha(sw/name) == digest, "Source/input mismatch: "+name)
    def load_one(module, src):
        spec = importlib.util.spec_from_file_location(module, src)
        obj = importlib.util.module_from_spec(spec)
        sys.modules[module] = obj
        spec.loader.exec_module(obj)
        return obj
    before = {k: sys.modules.get(k) for k in ("physics", "_repeat15_raster")}
    cache = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        physics = load_one("physics", sw/"physics.py")
        raster = load_one("_repeat15_raster", sw/"raster.py")
    finally:
        sys.dont_write_bytecode = cache
        for name, item in before.items():
            if item is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = item
    return physics, raster


def _figures(replay, out):
    """Copy the prior documented plots unchanged. Never relabel them as repeats."""
    manifest = replay/"MANIFEST.sha256"
    if not manifest.exists():
        return {"available": False, "note": "Software-only input. Use the original replay/plots and replay/plateau."}
    _require(_sha(manifest) == REPLAY_SHA, "Unexpected source diagram manifest")
    files = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        if not name.startswith(("plots/", "plateau/")):
            continue
        _require(_sha(replay/name) == digest, "Unexpected original diagram: "+name)
        dest = out/"original"/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as fp:
            fp.write((replay/name).read_bytes())
        _require(_sha(dest) == digest, "Diagram copy mismatch")
        files[name] = digest
    _require(len(files) == 16, "Expected complete original plot and plateau sets")
    return {"available": True, "scope": "Original single cycles only", "sha256": files}


def _csv(path, rows):
    _require(len(rows) > 0, "Empty summary")
    keys = tuple(rows[0])
    def fmt(x):
        if isinstance(x, (np.floating, float)):
            _require(math.isfinite(x), "Nonfinite table value")
            return format(float(x), ".15g")
        return x
    with path.open("x", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(keys)
        for row in rows:
            _require(tuple(row) == keys, "Inconsistent table columns")
            wr.writerow([fmt(row[k]) for k in keys])


def _json(path, record):
    with path.open("x", encoding="utf-8") as f:
        json.dump(record, f, allow_nan=False, indent=2)
        f.write("\n")


def _error(a, b, name, tolerance=1.e-8):
    _require(np.shape(a) == np.shape(b), "Shape mismatch: "+name)
    v = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    _require(v < tolerance, "Comparison failed: "+name)
    return v


def _join(programme, wait):
    """Two validated single-cycle forcings with an ambient interval between."""
    _require(isinstance(wait, (int, np.integer)) and wait >= 0, "Invalid wait")
    d = float(programme[-1, 0])
    _require(programme[0, 0] == 0 and programme[0, 1] == programme[-1, 1] == 0,
             "Cycles must start and finish at ambient")
    repeat = programme.copy()
    repeat[:, 0] += d + wait
    full = np.vstack((programme, repeat if wait else repeat[1:]))
    _require((np.diff(full[:, 0]) > 0).all() and full[-1, 0] == 2*d+wait,
             "Invalid composite clock")
    return full


def _offset_prior(sensor_baseline):
    """Initial equilibrium identifies a common level plus zero-sum offsets, by convention."""
    y = np.asarray(sensor_baseline, float)
    _require(y.shape == (4,) and np.isfinite(y).all(), "Need four equilibrium readings")
    mean = float(y.mean())
    relative = y - mean
    return mean, relative


def _envelopes(rates, amplitudes, elapsed):
    """Sufficient upper bounds for all subsequent real times, not estimates."""
    t = np.asarray(elapsed, float)
    _require(np.all(np.diff(rates) >= 0.) and rates[0] > 0. and np.min(t) >= 0.,
             "Sorted positive modes and nonnegative clocks required")
    w = np.exp(-t[:, None]*rates)
    terms = w[:, :, None] * amplitudes[None, :, :]
    prefix = np.cumsum(terms, axis=1)
    abel = np.linalg.norm(prefix, axis=2).max(axis=1)
    triangle = w @ np.linalg.norm(amplitudes, axis=1)
    _require(np.max(abel-triangle) < 1.e-9, "Prefix bound exceeds triangle bound")
    _require(np.all(np.diff(abel) <= 1.e-9) and np.all(np.diff(triangle) <= 1.e-9),
             "Nonmonotone bound on ordered wait grid")
    return abel, triangle


def _direction(path1, path2):
    """Increment directions at 1 Hz, without assigning a direction to zero motion."""
    first, second = np.diff(path1, axis=0), np.diff(path2, axis=0)
    a, b = np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=1)
    take = (a > 1.e-10) & (b > 1.e-10)
    dot = np.einsum("ij,ij->i", first, second)[take]
    denom = float((a[take]*b[take]).sum())
    cosine = float(np.clip(dot.sum()/denom, -1., 1.)) if denom > 0. else None
    return int(take.sum()), int((dot < 0.).sum()), cosine


def _first(values, level):
    loc = np.flatnonzero(np.asarray(values) <= level)
    return int(loc[0]) if loc.size else None


def _decisions(rows, level, after_grid_bound, duration):
    """Causal sensor triggers, exact hindsight scores and sufficient waits."""
    peak = np.array([row["peak_3d_nm"] for row in rows])
    suffix = np.maximum.accumulate(peak[::-1])[::-1]
    grid_stable = _first(suffix, level)
    tail_ok = bool(after_grid_bound <= level)
    stable = grid_stable if tail_ok else None
    def decision(wait):
        if wait is None:
            return {"wait_s": None}
        row = rows[wait]
        return dict(wait_s=wait, pair_wall_s=2*duration+wait,
                    actual_peak_nm=float(peak[wait]),
                    actual_rms_image_change_nm=float(row["rms_image_change_nm"]),
                    acceptable_at_this_wait=bool(peak[wait] <= level),
                    exceeds_level_nm=max(0.,float(peak[wait]-level)),
                    all_later_integer_pass=True if tail_ok and suffix[wait] <= level
                    else (False if suffix[wait] > level else None),
                    seconds_vs_stable_wait=wait-stable if stable is not None else None)
    choices = {"immediate": decision(0), "first_acceptable": decision(_first(peak,level)),
               "stable": decision(stable)}
    for method, col in (("four_corners", "uniform_proxy_nm"),
                        ("four_corners_exposure_clock", "uniform_forecast_nm"),
                        ("triangle", "triangle_nm"), ("abel", "abel_nm")):
        proxy = np.asarray([r[col] for r in rows])
        w = _first(proxy, level)
        mask = proxy <= level
        point = decision(w)
        point.update(indicator_at_start_nm=float(proxy[w]) if w is not None else None,
                     premature_grid_points=int(np.sum(mask & (peak > level))),
                     unnecessary_wait_grid_points=int(np.sum(~mask & (peak <= level))))
        choices[method] = point
        if method in ("triangle","abel"):
            _require(point["premature_grid_points"] == 0,
                     "A sufficient certificate failed the exposure audit")
    margin = float(np.min(abs(peak-level)))
    return dict(tolerance_nm=float(level), finite_grid_stable_wait_s=grid_stable,
                stable_wait_s=stable, min_abs_margin_nm=margin, near_boundary=margin <= EPS_NM,
                tail_certified_beyond_grid=tail_ok, decisions=choices)


def _motion_maps(raster, height, times, xyz):
    return raster.acquire(height, times, PITCH, xyz.reshape((*times.shape, 3)))


def _control(physics, raster, net, prog, height, times, cold, base_sensor,
             base_pixels, base_image):
    """Re-evaluate the identical cold start, not a hypothetical free physical reset."""
    tick = np.arange(len(cold), dtype=float)
    new = physics.exact(net, prog, tick)
    sensors = physics.readings(new, CHANNELS)
    pix = physics.exact(net, prog, times.ravel()) @ net.P
    image = _motion_maps(raster, height, times, pix)["distorted_nm"]
    return dict(state_max_K=_error(cold, new, "cold thermal control"),
                sensor_max_K=_error(sensors, base_sensor, "cold thermometer control"),
                xyz_max_abs_component_nm=_error(pix, base_pixels, "cold motion control"),
                image_max_nm=_error(image, base_image, "cold image control"),
                peak_3d_nm=float(np.linalg.norm(pix-base_pixels, axis=1).max()),
                physical_reset_duration_s=None,
                meaning="Two independent computations from identical ambient equilibrium")


def _constant_baseline_check(sensor0, samples):
    """Algebraic stress for the unknown baseline. No model refit or observation edits."""
    shift = np.asarray([1.1, -.7, .23, 2.2])
    mu, offsets = _offset_prior(sensor0+shift)
    return _error(samples-sensor0, (samples+shift)-(mu+offsets),
                  "unknown fixed offsets", 1.e-10)


def _check_join(physics, raster, net, prog, height, times, cold, y1, wait,
                state2, sensor2, pixels2, image2):
    """Direct piecewise-linear solve of the two-cycle forcing, at actual timestamps."""
    pair = _join(prog, wait)
    d = len(cold)-1
    start = d+wait
    tick = np.arange(2*d+wait+1, dtype=float)
    states = physics.exact(net, pair, tick)
    readings = physics.readings(states, CHANNELS)
    xyz = physics.exact(net, pair, start+times.ravel()) @ net.P
    image = _motion_maps(raster, height, times, xyz)["distorted_nm"]
    return dict(wait_s=int(wait), wall_s=len(tick)-1,
                cold_prefix_state_K=_error(cold, states[:d+1], "first-cycle state"),
                cold_prefix_sensor_K=_error(y1, readings[:d+1], "first-cycle sensor"),
                repeated_state_K=_error(state2, states[start:], "repeat state"),
                repeated_sensor_K=_error(sensor2, readings[start:], "repeat sensor"),
                repeated_xyz_nm=_error(pixels2, xyz, "repeat motion"),
                repeated_image_nm=_error(image2, image, "repeat image"),
                energy_and_matrix_exponential=physics.independent_balance(net, pair))


def _pixel_measurement(raster, height, times, pix1, image1, phase, weights, amp):
    residual = phase @ (amp*weights[:, None])
    pixels = pix1 + residual
    maps = _motion_maps(raster, height, times, pixels)
    image_delta = maps["distorted_nm"] - image1
    return residual, image_delta


def _mode_table(rates, z, mechanical, amp, first):
    records=[]
    for j, rate in enumerate(rates):
        initial = amp[j]
        at_first = initial*math.exp(-rate*first)
        records.append(dict(index=j, rate_per_s=rate, decay_s=1./rate,
            modal_coordinate_at_256=z[j], gain_x=mechanical[j,0],
            gain_y=mechanical[j,1], gain_z=mechanical[j,2],
            x_at_256_nm=initial[0], y_at_256_nm=initial[1], z_at_256_nm=initial[2],
            x_first_immediate_nm=at_first[0], y_first_immediate_nm=at_first[1],
            z_first_immediate_nm=at_first[2], norm_first_immediate_nm=np.linalg.norm(at_first)))
    return records


def _selected_waits(decisions):
    """At most seven maps, plus cold control. Independent checks bracket stable waits."""
    keep = {0}
    test = {0, MAX_WAIT}
    for item in decisions:
        w = item["stable_wait_s"]
        if w is not None:
            keep.add(w)
            if w > 0:
                test.add(w-1)
        if item["tolerance_nm"] == PRIMARY:
            for name in ("four_corners", "four_corners_exposure_clock", "abel"):
                w = item["decisions"][name]["wait_s"]
                if w is not None:
                    keep.add(w)
    _require(len(keep) <= 7, "Too many retained maps")
    return sorted(keep), sorted(test | keep)


def _case(label, prog, height, times, physics, raster, out, pulse):
    pulse()
    folder = out/label
    folder.mkdir()
    net = physics.apparatus()
    rates, U, _ = physics.modes(net)
    d = int(prog[-1,0])
    stage_zero = int(prog[np.flatnonzero(prog[:,1] > 0.)[-1]+1, 0])
    _require(d == 256 and d-stage_zero == {"A":72,"B":24}[label],
             "Unexpected programmed ambient tail")
    _require(len(net.C) == 40 and net.P.shape == (40,3), "Unexpected device dimensions")
    _require(tuple(physics.CORNERS) == CHANNELS, "Unexpected sensor order")
    _error(U.T @ (net.C[:,None]*U), np.eye(len(rates)), "modal orthogonality")
    tick = np.arange(d+1,dtype=float)
    cold = physics.exact(net, prog, tick)
    y1 = physics.readings(cold, CHANNELS)
    path1 = cold @ net.P
    pix1 = physics.exact(net, prog, times.ravel()) @ net.P
    image1 = _motion_maps(raster, height, times, pix1)["distorted_nm"]
    control = _control(physics,raster,net,prog,height,times,cold,y1,pix1,image1)
    balance = physics.independent_balance(net, prog)

    # No known end temperature is supplied to the corner rules. The modal
    # calculation is the deterministic predicted state for the prescribed input.
    z = U.T @ (net.C*cold[-1])
    mechanical = U.T @ net.P
    amp = z[:,None]*mechanical
    _error(amp.sum(axis=0), path1[-1], "signed end-mode sum")
    # All possible passive cooling histories share this same free trajectory.
    free_t = np.arange(MAX_WAIT+d+1,dtype=float)
    free_exp = np.exp(-free_t[:,None]*rates)
    free = (free_exp*z) @ U.T
    _error(free[0],cold[-1],"temperature at onset of free cooling")
    free_path = free @ net.P
    lagged = physics.readings(np.vstack((cold[:-1],free)), CHANNELS)[d:]
    _error(lagged[0], y1[-1], "sensor memory at end of cycle one")

    # Paired clock, fixed ambient baseline and uniform-response corner controls.
    baseline, offsets = _offset_prior(y1[0])
    baseline_vector = baseline+offsets
    baseline_check = _constant_baseline_check(y1[0], lagged)
    waits = np.arange(MAX_WAIT+1)
    corners = lagged[:len(waits)]-baseline_vector
    maximum_corner = np.max(np.abs(corners),axis=1)
    phase = np.exp(-times.ravel()[:,None]*rates)
    uniform = phase @ ((U.T @ net.C)[:,None]*mechanical)
    gain_uniform = float(np.linalg.norm(net.P.sum(axis=0)))
    gain_clock = float(np.linalg.norm(uniform,axis=1).max())
    first = float(times.min())
    abel, triangle = _envelopes(rates,amp,first+np.arange(MAX_WAIT+2))
    _csv(folder/"modes.csv", _mode_table(rates,z,mechanical,amp,first))

    # All 16,384 coordinates per wait. Discard each field after summarizing it.
    rows = []
    for w in range(MAX_WAIT+1):
        if w%32 == 0:
            pulse()
        delta, delta_h = _pixel_measurement(raster,height,times,pix1,image1,phase,free_exp[w],amp)
        norm2 = np.einsum("ij,ij->i",delta,delta)
        j = int(np.argmax(norm2))
        peak = math.sqrt(float(norm2[j]))
        _require(peak <= abel[w]+1.e-8, "Exposure maximum exceeds signed modal upper bound")
        path2 = path1 + free_path[w:w+d+1]
        count, backwards, alignment = _direction(path1,path2)
        r,c = divmod(j,times.shape[1])
        rows.append(dict(wait_s=w, total_ambient_before_restart_s=d-stage_zero+w,
            pair_wall_s=2*d+w, first_repeat_exposure_s=d+w+first,
            peak_3d_nm=peak, rms_3d_nm=math.sqrt(float(norm2.mean())),
            peak_row=r, peak_col=c, local_t_at_peak_s=times[r,c],
            delta_x_at_peak_nm=delta[j,0], delta_y_at_peak_nm=delta[j,1],
            delta_z_at_peak_nm=delta[j,2], rms_x_nm=raster.rms(delta[:,0]),
            rms_y_nm=raster.rms(delta[:,1]), rms_z_nm=raster.rms(delta[:,2]),
            rms_image_change_nm=raster.rms(delta_h),
            max_abs_image_change_nm=float(np.max(np.abs(delta_h))),
            mean_image_change_nm=float(delta_h.mean()),
            rms_lateral_height_change_nm=raster.rms(delta_h.ravel()-delta[:,2]),
            n_compared_1s_steps=count, n_opposed_1s_steps=backwards,
            weighted_direction_cosine=alignment,
            SW_relative_K=corners[w,0], SE_relative_K=corners[w,1],
            NW_relative_K=corners[w,2], NE_relative_K=corners[w,3],
            uniform_proxy_nm=maximum_corner[w]*gain_uniform,
            uniform_forecast_nm=maximum_corner[w]*gain_clock,
            abel_nm=abel[w], triangle_nm=triangle[w]))
    _csv(folder/"waits.csv",rows)
    decisions = [_decisions(rows, target, float(abel[-1]), d) for target in LEVELS]
    keep, check = _selected_waits(decisions)
    residuals, maps, repeated_states, readouts = [], [], [], []
    checks = []
    for w in check:
        pulse()
        state2 = cold + free[w:w+d+1]
        # The channel bias enters once. The second term has no duplicate bias.
        sensor2 = y1 + (lagged[w:w+d+1]-baseline_vector)
        delta, delta_h = _pixel_measurement(raster,height,times,pix1,image1,phase,free_exp[w],amp)
        _error(np.linalg.norm(delta,axis=1).max(), rows[w]["peak_3d_nm"], "saved maximum")
        _error(raster.rms(delta_h), rows[w]["rms_image_change_nm"], "saved map RMS")
        checks.append(_check_join(physics,raster,net,prog,height,times,cold,y1,w,
                                  state2,sensor2,pix1+delta,image1+delta_h))
        if w in keep:
            residuals.append(delta.reshape((*times.shape,3)))
            maps.append(delta_h)
            repeated_states.append(state2)
            readouts.append(sensor2)
    _require(len(residuals) == len(keep), "Missing selected map")
    with (folder/"selected.npz").open("xb") as f:
        np.savez_compressed(f, waits_s=np.asarray(keep,dtype=np.int64), pixel_time_s=times,
            programme=prog, time_1Hz_s=tick, stage_1Hz_K=np.interp(tick,*prog.T),
            cold_temperature_1Hz_K=cold, repeat_temperature_1Hz_K=np.stack(repeated_states),
            cold_sensor_1Hz_K=y1, repeat_sensor_1Hz_K=np.stack(readouts),
            sensitivity_nm_per_K=net.P, cold_path_1Hz_nm=path1,
            repeat_path_1Hz_nm=np.stack(repeated_states) @ net.P,
            cold_motion_nm=pix1.reshape((*times.shape,3)), cold_image_nm=image1,
            delta_motion_nm=np.stack(residuals), delta_image_nm=np.stack(maps))
    info = dict(programme=label, stage_knots_s_K=prog.tolist(),
        duration_s=d, built_in_ambient_tail_s=d-stage_zero,
        first_exposure_s=first, last_exposure_s=float(times.max()),
        exposures_per_scan=int(times.size), waits_checked=len(rows),
        controlled_cold_repeat=control, original_cycle_balance=balance,
        sensor_order=list(CHANNELS), sensor_lag_s=physics.LAG.tolist(),
        baseline_mean_K=baseline, baseline_zero_sum_offsets_K=offsets.tolist(),
        constant_shift_invariance_residual_K=baseline_check,
        uniform_gain_nm_per_K=gain_uniform, uniform_exposure_gain_nm_per_K=gain_clock,
        end_state_xyz_nm=path1[-1].tolist(), immediate=rows[0],
        beyond_grid_abel_nm=float(abel[-1]), decisions=decisions,
        saved_waits_s=keep, concatenated_forcing_checks=checks)
    return info


def run(software, out, heartbeat=None):
    """Run only from a supervised, isolated one-thread worker.

    software is the unchanged replay/software path. out must be a fresh
    directory with an existing parent. heartbeat is a no-argument callable
    which raises if the parent process's safety conditions cease to hold.
    The return value is the same summary saved in out/summary.json.
    """
    _require(__debug__, "Enable assertion checks")
    _require(heartbeat is None or callable(heartbeat), "Invalid supervisor callback")
    started = time.process_time()
    def pulse():
        if heartbeat is not None:
            heartbeat()
        if time.process_time()-started > 540.:
            raise TimeoutError("Repeat analysis approached its CPU allowance")
    pulse()
    sw = Path(software).resolve(strict=True)
    destination = Path(out)
    _require(sw.is_dir() and not destination.exists() and not destination.is_symlink()
             and destination.parent.is_dir(), "Choose a fresh output path with an existing parent")
    target = destination.resolve()
    _require(not target.is_relative_to(sw), "Refuse output inside original software")
    physics, raster = _load(sw)
    import scipy
    data = sw/"inputs"/"standard"
    programmes = {q: raster.programme(raster.bytes_at(data/(q+".csv"),32000)) for q in ("A","B")}
    height = raster.surface(raster.bytes_at(data/"surface.npy",9_000_000))
    raster_data = raster.bytes_at(data/"raster.csv",8_000_000)
    clocks = [raster.trajectory(raster_data,prog[-1,0],PITCH) for prog in programmes.values()]
    _require(height.shape == (288,288) and clocks[0].shape == (128,128)
             and np.array_equal(*clocks), "Unmatched prescribed input geometry")
    r,c = np.indices(clocks[0].shape)
    _error(clocks[0],96.+1.25*r+1.05*(c+.5)/128.,"original pixel midpoint convention")
    target.mkdir()
    original = _figures(sw.parent,target)
    results = {}
    for label, prog in programmes.items():
        pulse()
        with np.errstate(under="ignore", divide="raise", over="raise", invalid="raise"):
            results[label] = _case(label,prog,height,clocks[0],physics,raster,target,pulse)
    summary = dict(
        scope="Two prescribed repeated programmes on one deterministic simulated AFM. No hardware.",
        software_input_sha256=SOURCES, repeat_module_sha256=_sha(Path(__file__).resolve()),
        python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
        primary_tolerance_nm=PRIMARY, sensitivity_tolerances_nm=[0.2,2.0],
        numeric_caution_nm=EPS_NM, max_extra_wait_s=MAX_WAIT,
        target="Peak Euclidean XYZ difference over matched pixel midpoints from a single cold scan.",
        units="Seconds, nanometres and kelvin above the same equilibrium.",
        wall="Two complete 256 s cycles plus the additional wait.",
        scan_samples_per_pair=32768, sensor_clock="Four 1 Hz traces through both cycles and wait.",
        original_figures=original, cases=results)
    _json(target/"summary.json",summary)
    pulse()
    files=sorted(p for p in target.rglob("*") if p.is_file())
    hashes={p.relative_to(target).as_posix():_sha(p) for p in files}
    text="".join(f"{digest}  {name}\n" for name,digest in hashes.items())
    _require(sum(p.stat().st_size for p in files)+len(text.encode("ascii")) < 20_000_000,
             "Analysis exceeded output size limit")
    pulse()
    with (target/"repeat.sha256").open("x",encoding="ascii") as f:
        f.write(text)
    return summary

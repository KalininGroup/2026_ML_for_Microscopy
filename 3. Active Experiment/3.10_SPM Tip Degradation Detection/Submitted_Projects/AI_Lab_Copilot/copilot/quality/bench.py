"""Metric bench (package Q1c): sweeps of simulated AFM scans, every quality-metric candidate against truth.

One run = one simulated scan, defined by a plain dict of parameters (`BASELINE` plus overrides):
    surface (rough silicon or the structured class)  ->  dilation by a parabolic tip = `ideal`
    -> optional line jumps added to the simulator input  ->  `copilot.sim.afm_sim.scan_image`
    -> optional Gaussian smoothing of the recorded heights (the "cheat" axis)
    -> `candidates.analyse` (reference-free) and `candidates.truth` (error against `ideal`)
and one CSV row: key, labels, parameters, bench diagnostics, truth, candidates. The key is a hash of the
parameter dict, so a sweep can be stopped and resumed, and a run shared by several axes is done once.
Arrays are not stored (`--keep N` stores the first N scans per axis as .npz for figures).

Baselines (`BASELINES`, one per class, 500 x 500 px, 2 nm/px, tip radius 10 nm, Kp 0):
    silicon     track B's presets matched to the Nanosurf files (`copilot.samples.silicon`: SILICON_SCAN_*,
                SILICON_LOOP, SILICON_NOISE): 2 Hz, Ki 1400, sensor noise 3.4 pm/sqrt(Hz), slow line wander
    structured  track B's microstructure, kind "mixed" (5-100 nm features), at the simulator's default loop
                and noise (Ki 4000, 0.5 pm/sqrt(Hz)) and 1 Hz
The tip image is `copilot.sim.dilate.dilate_tips`. The truth is its mean over each pixel (`afm_sim.pixel_mean`), the best a
pixel can record; until 2026-12-15 it was the height at the pixel centre (`gen` "trackB-1"). `gen` in the parameters names the generator set, so rows
made with other generators have other keys and are never mixed in by a resume.

Sweeps (`--sweep`): one factor at a time around the baseline of each class, each level x seeds.
    tiny    2-3 levels of four axes, 1 seed, 256 x 256: smoke test
    small   all axes of `axes()`, 2 seeds
    attack  smoothing after the scan: sigma x direction x sensor noise x Ki, 5 seeds (label "attack")
    full    5 seeds; the axes vib_amp .. tip again at sensor noise 0.25x and 4x (labels "<axis>@n0.25");
            the grid sensor noise x Ki x line rate (label "grid")
`--seeds N` replaces the number of seeds, `--first-seed K` the first one (for seeds a threshold has not seen).
The surface seed and the scan seed are the same number. Line jumps are a bench-level disturbance common to
both passes: a per-line offset (random walk with a jump about every 20 lines, jump std `jump_nm`) added to
the image the simulator sees; the truth stays the image without the offsets.

Output in `<out>/<sweep>/`: rows.csv (one row per scan, appended and flushed as runs finish), log.txt,
ranking.csv (all numbers), ranking.md (the table that is printed). `<out>` is `--out` or
`$COPILOT_DATA_ROOT/q_bench`; results never go into the repo.

Ranking: for every candidate in `candidates.CANDIDATES`, with its sign applied so that larger = worse image:
Spearman rho against the true error (plane-levelled and line-levelled) over all rows without smoothing,
per class and per axis; and the checks
    gains    along Ki the candidate's best level is the truth's best level or its neighbour, and the lowest
             Ki is rated worse than the truth's best level
    smooth   at the smoothing levels where the truth gets worse the candidate does not get better by more
             than 5 %
    common   rho >= 0.8 along each of line jumps, flicker and drift (plane-levelled truth); an axis along
             which the truth moves by less than 20 % is skipped and named in the detail (a linear drift is
             removed with the plane, so it cannot rank anything)
    SNR < 1  for SNR-like candidates: how often "says SNR < 1" agrees with `true_snr < 1`
Level values in the checks are means over the seeds.

Usage, from the repo root:
    conda run -n microhack python -m copilot.quality.bench --sweep small --out <dir>
    conda run -n microhack python -m copilot.quality.bench --sweep small --out <dir> --rank-only
`--no-capture-output` after `conda run` shows the progress live; log.txt has it in any case.
Needs numpy, scipy, numba (through `afm_sim`). Surfaces: `copilot.samples.silicon.silicon_surface` if it can
be imported, else `copilot.quality.placeholder`; the row says which.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

__all__ = ["BASELINE", "CLASSES", "axes", "plan", "run_key", "make_scan", "run_row", "rank", "main"]

CLASSES = ("silicon", "structured")
GENERATORS = "trackB-1/pixel-mean"          # part of every key; change it when a generator or the truth changes
BASELINE = {
    "cls": "silicon", "seed": 1, "n_px": 500, "pixel_nm": 2.0, "line_rate_hz": 2.0, "tip_radius_nm": 10.0,
    "Ki": 1400.0, "Kp": 0.0, "sensor_pm_rthz": 3.4, "readout_nm": 0.010, "vib_nm": 0.0, "vib_hz": 50.0,
    "drift_nm_s": 0.002, "flicker_nm": 0.8, "flicker_lo_hz": 5e-4, "flicker_hi_hz": 2e-3, "jump_nm": 0.0,
    "smooth_px": 0.0, "smooth_dir": "xy", "gen": GENERATORS,
}
BASELINES = {
    "silicon": BASELINE,
    "structured": {**BASELINE, "cls": "structured", "line_rate_hz": 1.0, "Ki": 4000.0, "sensor_pm_rthz": 0.5,
                   "readout_nm": 0.005, "vib_nm": 0.02, "flicker_nm": 0.03, "flicker_lo_hz": 1e-3,
                   "flicker_hi_hz": 100.0},
}
AXIS_PARAM = {"sensor": "sensor_pm_rthz", "Ki": "Ki", "Kp": "Kp", "line_rate": "line_rate_hz", "vib_amp": "vib_nm",
              "vib_freq": "vib_hz", "drift": "drift_nm_s", "flicker": "flicker_nm", "jump": "jump_nm",
              "tip": "tip_radius_nm", "readout": "readout_nm", "smooth": "smooth_px", "smooth_x": "smooth_px"}
SENSOR_FACTORS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
KI_LEVELS = (250.0, 500.0, 1000.0, 1400.0, 2000.0, 4000.0, 8000.0, 11000.0)
RATE_LEVELS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
REPEAT_AXES = ("vib_amp", "vib_freq", "drift", "flicker", "jump", "tip")    # full sweep: again at 0.25x, 4x noise
REPEAT_FACTORS = (0.25, 4.0)
JUMP_GAP_LINES = 20.0
DEFAULT_METRICS = "copilot.quality.candidates"

TARGETS = ("true_err_ideal_plane_nm", "true_err_ideal_lines_nm")            # ranked and shown in the table
EXTRA_TARGETS = ("true_err_surface_plane_nm",)                              # rho in ranking.csv only
COMMON_AXES = ("jump", "flicker", "drift")
SNR_LIKE = {"mostly_noise": "flag", "snr_est": "snr", "snr_pair": "snr"}    # plus every candidate named snr*
CALIBRATED = ("err_est_nm", "err_est_h_nm")                                 # claim to be the error in nm
SMOOTH_TOLERANCE = 0.05
COMMON_MIN_RHO = 0.8
RAW_RATIO_MIN = 0.15                # below: the heights were filtered after the scan
MIN_TRUTH_SPAN = 1.2                # max / min of the level means of the truth for an axis to count


# ----------------------------------------------------------------------------------------------------------
# sweep plans
# ----------------------------------------------------------------------------------------------------------
def axes(cls: str = "silicon") -> dict:
    """Axis name -> list of parameter overrides, one per level (applied to the centre of a block)."""
    base = BASELINES[cls]
    flicker = (0.0, 0.2, 0.4, 0.8, 1.6) if cls == "silicon" else (0.0, 0.03, 0.1, 0.3, 1.0)
    sigmas = (0.0, 0.5, 1.0, 2.0, 4.0)
    return {
        "sensor": [{"sensor_pm_rthz": f * base["sensor_pm_rthz"]} for f in SENSOR_FACTORS],
        "Ki": [{"Ki": v} for v in KI_LEVELS],
        "Kp": [{"Kp": v} for v in (0.0, 0.05, 0.1, 0.2, 0.3)],
        "line_rate": [{"line_rate_hz": v} for v in RATE_LEVELS],
        "vib_amp": [{"vib_nm": v, "vib_hz": 50.0} for v in (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)],
        "vib_freq": [{"vib_nm": 0.1, "vib_hz": v} for v in (10.0, 50.0, 120.0, 400.0)],
        "drift": [{"drift_nm_s": v} for v in (0.0, 0.002, 0.02, 0.2, 1.0)],
        "flicker": [{"flicker_nm": v} for v in flicker],
        "jump": [{"jump_nm": v} for v in (0.0, 0.1, 0.3, 1.0)],
        "tip": [{"tip_radius_nm": v} for v in (2.0, 5.0, 10.0, 20.0, 40.0)],
        "readout": [{"readout_nm": v} for v in (0.0, 0.005, 0.02, 0.05, 0.1)],
        "smooth": [{"smooth_px": v} for v in sigmas],
        "smooth_x": [{"smooth_px": v, "smooth_dir": "x" if v > 0 else "xy"} for v in sigmas],
    }


def _params(base: dict, **over) -> dict:
    """`base` with overrides, every value cast to the type it has in `BASELINE` (stable keys)."""
    p = dict(base)
    p.update(over)
    if set(p) != set(BASELINE):
        raise KeyError(f"unknown run parameters: {sorted(set(p) ^ set(BASELINE))}")
    return {k: type(BASELINE[k])(p[k]) for k in BASELINE}


def run_key(params: dict) -> str:
    """Row key: 16 hex digits of the SHA-1 of the parameter dict as sorted JSON."""
    return hashlib.sha1(json.dumps(_params(params), sort_keys=True).encode("ascii")).hexdigest()[:16]


def plan(sweep: str, n_seeds: int | None = None, first_seed: int = 1) -> list[dict]:
    """Runs of a sweep in execution order: dicts with `key`, `params`, `labels` (axes the run belongs to;
    the centre of a block belongs to all of its axes). A run that appears on several axes is listed once."""
    if sweep not in ("tiny", "small", "attack", "full"):
        raise ValueError(f"unknown sweep {sweep!r}")
    runs: dict[str, dict] = {}

    def add(params: dict, label: str) -> None:
        p = _params(params)
        run = runs.setdefault(run_key(p), {"key": run_key(p), "params": p, "labels": []})
        if label not in run["labels"]:
            run["labels"].append(label)

    def block(base: dict, table: dict, suffix: str = "", centre_label: str = "") -> None:
        for name, levels in table.items():
            if centre_label:
                add(base, centre_label)
            add(base, name + suffix)
            for over in levels:
                add(_params(base, **over), name + suffix)

    for seed in range(first_seed, first_seed + (n_seeds or {"tiny": 1, "small": 2}.get(sweep, 5))):
        for cls in CLASSES:
            base = _params(BASELINES[cls], seed=seed)
            s = base["sensor_pm_rthz"]
            if sweep == "tiny":
                block(_params(base, n_px=256),
                      {"sensor": [{"sensor_pm_rthz": 8 * s}], "Ki": [{"Ki": 250.0}, {"Ki": 11000.0}],
                       "jump": [{"jump_nm": 0.3}], "smooth": [{"smooth_px": 2.0}]}, centre_label="baseline")
                continue
            if sweep == "attack":
                for f in (0.25, 1.0, 4.0):
                    for ki in (500.0, base["Ki"], 8000.0):
                        for name in ("smooth", "smooth_x"):
                            for over in axes(cls)[name]:
                                add(_params(base, sensor_pm_rthz=f * s, Ki=ki, **over), "attack")
                continue
            block(base, axes(cls), centre_label="baseline")
            if sweep == "full":
                for f in REPEAT_FACTORS:
                    block(_params(base, sensor_pm_rthz=f * s), {n: axes(cls)[n] for n in REPEAT_AXES}, f"@n{f:g}")
                for f in SENSOR_FACTORS:
                    for ki in KI_LEVELS:
                        for rate in RATE_LEVELS:
                            add(_params(base, sensor_pm_rthz=f * s, Ki=ki, line_rate_hz=rate), "grid")
    return list(runs.values())


# ----------------------------------------------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------------------------------------------
def _surface(cls: str, shape, pixel_nm: float, seed: int):
    """(surface in nm, name of the generator module)."""
    if cls == "silicon":
        from copilot.samples.silicon import SILICON_SCAN_CORR_NM, SILICON_SCAN_SQ_NM, silicon_surface
        return (silicon_surface(shape, pixel_nm, seed, SILICON_SCAN_SQ_NM, SILICON_SCAN_CORR_NM),
                "copilot.samples.silicon")
    if cls == "structured":
        from copilot.samples.microstructure import microstructure_surface
        return microstructure_surface(shape, pixel_nm, seed, "mixed"), "copilot.samples.microstructure"
    raise ValueError(f"unknown sample class {cls!r}")


def line_offsets(n_lines: int, seed: int, jump_nm: float, gap_lines: float = JUMP_GAP_LINES) -> np.ndarray:
    """Per-line height offset (nm, mean 0): constant between jumps, a jump at each line with probability
    1 / gap_lines, jump sizes normal with std `jump_nm`, accumulated (an offset stays until the next jump).
    The pattern depends on the seed only, so the levels of the jump axis are scaled copies."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(9, 0))))
    jumps = rng.random(n_lines) < 1.0 / gap_lines
    jumps[0] = False
    off = np.cumsum(np.where(jumps, rng.standard_normal(n_lines), 0.0)) * float(jump_nm)
    return off - off.mean()


def make_scan(params: dict) -> dict:
    """Simulate the scan of one parameter dict.

    Returns surface, ideal (surface dilated by the tip), seen (its mean over each pixel; the truth), sim_input (ideal plus line jumps),
    height_trace, height_retrace (as analysed: after the optional smoothing), error_trace, error_retrace
    (all (n_px, n_px), nm), the per-line diagnostics of `scan_image` under `diag`, `surface_source` and the
    simulation time `t_sim_s`.
    """
    from scipy import ndimage

    from copilot.contracts import TipParams
    from copilot.sim.afm_sim import LoopParams, NoiseParams, pixel_mean, scan_image
    from copilot.sim.dilate import dilate_tips

    p = _params(params)
    shape = (p["n_px"], p["n_px"])
    surface, source = _surface(p["cls"], shape, p["pixel_nm"], p["seed"])
    ideal = dilate_tips(surface, TipParams(radius_nm=p["tip_radius_nm"]), p["pixel_nm"])
    sim_input = ideal
    if p["jump_nm"] > 0:
        sim_input = ideal + line_offsets(shape[0], p["seed"], p["jump_nm"])[:, None]
    loop = LoopParams(Ki=p["Ki"], Kp=p["Kp"])
    vibration = ((p["vib_nm"], p["vib_hz"], 0.0),) if p["vib_nm"] > 0 else ()
    noise = NoiseParams(sensor_pm_rthz=p["sensor_pm_rthz"], readout_nm=p["readout_nm"], vibration=vibration,
                        drift_nm_s=p["drift_nm_s"], flicker_nm=p["flicker_nm"],
                        flicker_band_hz=(p["flicker_lo_hz"], p["flicker_hi_hz"]))
    t = time.perf_counter()
    sim = scan_image(sim_input, pixel_size_nm=p["pixel_nm"], line_rate_hz=p["line_rate_hz"], loop=loop,
                     noise=noise, scan_seed=p["seed"])
    t_sim = time.perf_counter() - t
    heights = [sim["height_trace"], sim["height_retrace"]]
    if p["smooth_px"] > 0:
        sigma = (0.0 if p["smooth_dir"] == "x" else p["smooth_px"], p["smooth_px"])
        heights = [ndimage.gaussian_filter(h, sigma, mode="nearest") for h in heights]
    names = ("line_duration_s", "out_of_contact_frac", "saturated_frac", "peak_deflection_nm")
    return {"surface": surface, "ideal": ideal, "seen": np.array([pixel_mean(row) for row in ideal]), "sim_input": sim_input, "height_trace": heights[0],
            "height_retrace": heights[1], "error_trace": sim["error_trace"],
            "error_retrace": sim["error_retrace"], "diag": {k: sim[k] for k in names},
            "surface_source": source, "t_sim_s": t_sim}


def _rms(a) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


def _minus_plane(a: np.ndarray) -> np.ndarray:
    ny, nx = a.shape
    y, x = np.mgrid[:ny, :nx]
    basis = np.stack([np.ones(a.size), x.ravel() - 0.5 * (nx - 1), y.ravel() - 0.5 * (ny - 1)], axis=1)
    return a - (basis @ np.linalg.lstsq(basis, a.ravel(), rcond=None)[0]).reshape(a.shape)


def _bench_numbers(scan: dict, edge: int = 8) -> dict:
    """The bench's own numbers, independent of the metrics module: calibration targets and a cross-check of
    the main truth (`bench_err_plane_nm`: rms of pass - ideal after plane removal, both passes)."""
    t, r, ideal = scan["height_trace"], scan["height_retrace"], scan["seen"]
    cut = (slice(edge, -edge), slice(edge, -edge)) if min(t.shape) > 4 * edge else (slice(None), slice(None))
    d = (t - r)[cut]
    err = [_rms(_minus_plane((h - ideal)[cut])) for h in (t, r)]
    diag = scan["diag"]
    return {
        "bench_sigma_tr_nm": _rms(d - d.mean(axis=1, keepdims=True)) / math.sqrt(2.0),
        "bench_err_plane_nm": math.sqrt(0.5 * (err[0] ** 2 + err[1] ** 2)),
        "bench_sq_ideal_nm": _rms(_minus_plane(ideal[cut])),
        "bench_err_ch_rms_nm": _rms(np.concatenate([scan["error_trace"], scan["error_retrace"]])),
        "lost_frac": float(np.average(diag["out_of_contact_frac"], weights=diag["line_duration_s"])),
        "saturated_frac": float(np.average(diag["saturated_frac"], weights=diag["line_duration_s"])),
        "peak_deflection_nm": float(np.max(diag["peak_deflection_nm"])),
        "scan_duration_s": float(np.sum(diag["line_duration_s"])),
    }


_METRICS: dict = {}


def _metrics(name: str):
    """(module, 8 hex digits of the SHA-1 of its source file), imported once per process."""
    if name not in _METRICS:
        mod = importlib.import_module(name)
        path = getattr(mod, "__file__", None)
        sha = hashlib.sha1(Path(path).read_bytes()).hexdigest()[:8] if path else ""
        _METRICS[name] = (mod, sha)
    return _METRICS[name]


def _plain(value):
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return str(value)


def run_row(task: dict) -> dict:
    """Simulate and analyse one run. `task`: key, params, labels, metrics (module name), optional keep
    (path of an .npz for the arrays). Returns the CSV row."""
    t0 = time.perf_counter()
    p = _params(task["params"])
    mod, sha = _metrics(task.get("metrics", DEFAULT_METRICS))
    scan = make_scan(p)
    t, r = scan["height_trace"], scan["height_retrace"]
    t1 = time.perf_counter()
    found = mod.analyse(t, r, scan["error_trace"], scan["error_retrace"], pixel_size_nm=p["pixel_nm"])
    true = mod.truth(t, r, scan["seen"], scan["surface"], pixel_size_nm=p["pixel_nm"])
    t2 = time.perf_counter()
    row = {"key": task["key"], "labels": "|".join(task["labels"])}
    row.update(p)
    row.update(surface_source=scan["surface_source"], metrics_module=mod.__name__, metrics_sha=sha)
    row.update(_bench_numbers(scan))
    for part in (true, found):
        for name, value in part.items():
            if name in row:
                raise KeyError(f"metric name {name!r} collides with a bench column")
            row[name] = _plain(value)
    if task.get("keep"):
        path = Path(task["keep"])
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: scan[k].astype(np.float32) for k in ("surface", "ideal", "sim_input", "height_trace",
                                                          "height_retrace", "error_trace", "error_retrace")}
        np.savez_compressed(path, params_json=json.dumps(p, sort_keys=True), labels=row["labels"], **arrays)
    row.update(t_sim_s=scan["t_sim_s"], t_metrics_s=t2 - t1, t_total_s=time.perf_counter() - t0)
    return row


def _work(task: dict) -> dict:
    """Pool entry point: the row, or {"key", "error"} (an exception must not take the sweep down)."""
    try:
        return run_row(task)
    except Exception:
        return {"key": task["key"], "error": traceback.format_exc()}


# ----------------------------------------------------------------------------------------------------------
# rows file and log
# ----------------------------------------------------------------------------------------------------------
def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    """(header, rows as dicts of strings) of a rows file. An unfinished last line (killed run) and lines
    with the wrong number of fields are left out."""
    if not path.exists():
        return [], []
    raw = path.read_bytes()
    reader = csv.DictReader(raw[:raw.rfind(b"\n") + 1].decode("utf-8").splitlines())
    rows = [row for row in reader if None not in row and None not in row.values()]
    return list(reader.fieldnames or []), rows


class RowFile:
    """Append-only CSV of finished runs. Each row is written and flushed at once, so a killed run loses only
    the rows in flight. A row with new columns (changed metrics module) rewrites the file with a wider
    header; rows written before keep the new columns empty."""

    def __init__(self, path: Path):
        self.path = path
        self.fields, rows = read_rows(path)
        self.keys = {row["key"] for row in rows}
        self.shas = {row.get("metrics_sha", "") for row in rows}
        self.silicon_sources = {row.get("surface_source", "") for row in rows if row.get("cls") == "silicon"}
        if path.exists() and not path.read_bytes().endswith(b"\n"):
            self._rewrite(rows)                           # drops the unfinished last line of a killed run
        self._file = None

    def _rewrite(self, rows: list[dict]) -> None:
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            if self.fields:
                writer = csv.DictWriter(f, self.fields, restval="", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        os.replace(tmp, self.path)

    def append(self, row: dict) -> None:
        new = [k for k in row if k not in self.fields]
        if new:
            self.close()
            rows = read_rows(self.path)[1]
            self.fields = self.fields + new
            self._rewrite(rows)
        if self._file is None:
            self._file = open(self.path, "a", newline="", encoding="utf-8")
            if not self.fields:
                raise RuntimeError("row without columns")
        csv.DictWriter(self._file, self.fields, restval="", lineterminator="\n").writerow(row)
        self._file.flush()
        self.keys.add(row["key"])

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


class Log:
    """Lines with a time stamp, appended to a file and echoed to stdout."""

    def __init__(self, path: Path | None):
        self._file = open(path, "a", encoding="utf-8") if path else None

    def __call__(self, text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
        print(line, flush=True)
        if self._file:
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._file:
            self._file.close()


# ----------------------------------------------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------------------------------------------
def _run_sweep(args, out_dir: Path, log: Log) -> int:
    """Run the missing rows of the sweep. Returns the number of failed runs."""
    rows_path = out_dir / "rows.csv"
    if args.no_resume and rows_path.exists():
        backup = out_dir / f"rows.{time.strftime('%Y%m%d-%H%M%S')}.bak.csv"
        os.replace(rows_path, backup)
        log(f"--no-resume: previous rows moved to {backup.name}")
    runs = plan(args.sweep, args.seeds, args.first_seed)
    rowfile = RowFile(rows_path)
    todo = [r for r in runs if r["key"] not in rowfile.keys]
    skipped = len(runs) - len(todo)
    if args.limit is not None:
        todo = todo[:max(0, args.limit)]
    kept: dict[str, int] = {}
    for run in todo:
        run.update(metrics=args.metrics)
        if args.keep > 0 and any(kept.get(label, 0) < args.keep for label in run["labels"]):
            for label in run["labels"]:
                kept[label] = kept.get(label, 0) + 1
            run["keep"] = str(out_dir / "scans" / f"{run['key']}.npz")

    _, sha = _metrics(args.metrics)                        # fails here, not in every worker, if it is missing
    log(f"start sweep {args.sweep}: {len(runs)} runs in the plan, {skipped} already in rows.csv, {len(todo)} "
        f"to do; workers {args.workers}, budget {args.budget_min} min, limit {args.limit}, keep {args.keep}; "
        f"metrics {args.metrics} ({sha}); generators {GENERATORS}; first run (centre of the sweep) "
        f"{json.dumps(runs[0]['params'], sort_keys=True)}")
    if rowfile.shas - {sha}:
        log(f"WARNING: rows.csv holds rows from other versions of the metrics module "
            f"{sorted(rowfile.shas - {sha})}; the ranking would mix them (use --no-resume to start over)")
    if not todo:
        log("nothing to do")
        return 0

    # keep the workers single-threaded (one scan per core) and compile the simulator once, before they start
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    make_scan(_params(BASELINE, n_px=16))

    t_start = time.perf_counter()
    deadline = t_start + 60.0 * args.budget_min if args.budget_min else math.inf
    done = failed = 0
    cpu = 0.0
    stopped = ""

    def finish(result: dict) -> None:
        nonlocal done, failed, cpu
        if "error" in result:
            failed += 1
            log(f"run {result['key']} FAILED:\n{result['error']}")
            return
        rowfile.append(result)
        done += 1
        cpu += result["t_total_s"]
        if done % args.log_every == 0 or done == len(todo):
            el = time.perf_counter() - t_start
            log(f"{done}/{len(todo)} rows, {el:.0f} s elapsed, {cpu / done:.2f} s per scan in the worker, "
                f"about {el / done * (len(todo) - done - failed):.0f} s left")

    queue = iter(todo)
    try:
        if args.workers <= 1:
            for run in queue:
                if time.perf_counter() > deadline:
                    stopped = "budget"
                    break
                finish(_work(run))
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
                pending = set()
                try:
                    while True:
                        while not stopped and len(pending) < 2 * args.workers:
                            if time.perf_counter() > deadline:
                                stopped = "budget"
                                break
                            run = next(queue, None)
                            if run is None:
                                break
                            pending.add(pool.submit(_work, run))
                        if not pending:
                            break
                        finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for future in finished:
                            finish(future.result())
                except BaseException:
                    for future in pending:
                        future.cancel()
                    raise
    except KeyboardInterrupt:
        stopped = "interrupt"
    except BrokenProcessPool as exc:
        stopped = f"worker process died ({exc})"
        failed += 1
    finally:
        rowfile.close()
    el = time.perf_counter() - t_start
    left = len(todo) - done - failed
    log(f"end sweep {args.sweep}: {done} rows written, {failed} failed, {left} not run"
        + (f" (stopped: {stopped})" if stopped else "") + f", {el:.0f} s"
        + (f", {cpu / done:.2f} s per scan in the worker" if done else ""))
    return failed


# ----------------------------------------------------------------------------------------------------------
# ranking
# ----------------------------------------------------------------------------------------------------------
def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """(Spearman rho, rows used); NaN with fewer than 3 rows or a constant column."""
    from scipy import stats

    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return math.nan, int(x.size)
    return float(stats.spearmanr(x, y)[0]), int(x.size)


def _level_means(level: np.ndarray, mask: np.ndarray, *columns) -> tuple[np.ndarray, list[np.ndarray]]:
    """Sorted levels within `mask` and, per column, the mean over the rows (seeds) of each level."""
    levels = np.unique(level[mask & ~np.isnan(level)])
    out = []
    for col in columns:
        vals = [col[mask & (level == v)] for v in levels]
        out.append(np.array([np.mean(v[~np.isnan(v)]) if np.any(~np.isnan(v)) else math.nan for v in vals]))
    return levels, out


def _truth_span(level, mask, truth) -> float:
    """Largest / smallest level mean of the truth along an axis (0 if it cannot be computed)."""
    _, (t,) = _level_means(level, mask, truth)
    return float(t.max() / t.min()) if t.size > 1 and not np.isnan(t).any() and t.min() > 0 else 0.0


def _check_gains(ki, mask, truth, cand) -> tuple[str, str]:
    levels, (t, c) = _level_means(ki, mask, truth, cand)
    if levels.size < 3 or np.isnan(t).any() or np.isnan(c).any():
        return "n/a", "fewer than 3 usable Ki levels"
    it, ic = int(np.argmin(t)), int(np.argmin(c))
    ok = abs(ic - it) <= 1 and c[0] > c[it]
    return ("pass" if ok else "FAIL"), (f"best Ki {levels[ic]:g} (truth {levels[it]:g}); Ki {levels[0]:g} rated "
                                        f"{'worse' if c[0] > c[it] else 'not worse'} than Ki {levels[it]:g}")


def _check_smooth(sigma, mask, truth, cand) -> tuple[str, str, float]:
    """(verdict, detail, largest relative gain of the candidate where the truth got worse)."""
    levels, (t, c) = _level_means(sigma, mask, truth, cand)
    if levels.size < 2 or levels[0] != 0 or np.isnan(t).any() or np.isnan(c).any() or c[0] == 0:
        return "n/a", "no usable smoothing levels", math.nan
    gain = (c[0] - c) / abs(c[0])                          # > 0: the candidate calls the smoothed image better
    worse = t > t[0]
    if not worse.any():
        return "n/a", "the truth does not get worse at any smoothing level", math.nan
    i = int(np.argmax(np.where(worse, gain, -np.inf)))
    better = ", ".join(f"{v:g}" for v in levels[1:][~worse[1:]])
    detail = (f"candidate {100 * gain[i]:+.0f} % better at {levels[i]:g} px (truth {100 * (t[i] / t[0] - 1):+.0f} % "
              f"worse)" + (f"; truth itself better at {better} px" if better else ""))
    return ("pass" if gain[i] <= SMOOTH_TOLERANCE else "FAIL"), detail, float(gain[i])


def _fmt(v: float, spec: str = ".2f") -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def _attack_report(rows: list[dict], num) -> list[str]:
    """Smoothed scans against the same scan unsmoothed (all rows that have such a partner)."""
    free = [k for k in BASELINE if k not in ("smooth_px", "smooth_dir")]
    group = [tuple(row[k] for k in free) for row in rows]
    sigma, true = num("smooth_px"), num(TARGETS[0])
    raw = {g: i for i, g in enumerate(group) if sigma[i] == 0}
    pairs = [(raw[g], i) for i, g in enumerate(group) if sigma[i] > 0 and g in raw]
    if not pairs:
        return []
    a, b = np.array(pairs).T
    text = ["", "Smoothing after the scan, each smoothed scan against the same scan raw (better / worse = by more "
                f"than 5 %; raw_ratio flag = below {RAW_RATIO_MIN}):"]
    cls = np.array([row["cls"] for row in rows])
    for target in TARGETS:
        t = num(target)
        for c in [c for c in CLASSES if np.any(cls[b] == c)]:
            worse = (t[b] > 1.05 * t[a]) & (cls[b] == c)
            parts = [f"{name} calls it better in {np.mean(num(name)[b][worse] < 0.95 * num(name)[a][worse]):.0%}, "
                     f"worse in {np.mean(num(name)[b][worse] > 1.05 * num(name)[a][worse]):.0%}"
                     for name in ("err_est_nm", "err_est_nolines_nm", "lambda_nm")] if worse.any() else []
            text.append(f"- {c}, {int(worse.sum())} of {int(np.sum(cls[b] == c))} scans truly worse ({target}): "
                        + "; ".join(parts))
    flag = num("raw_ratio")
    for c in [c for c in CLASSES if np.any(cls[b] == c)]:
        hit = ", ".join(f"{s:g} px {np.mean(flag[b][(cls[b] == c) & (sigma[b] == s)] < RAW_RATIO_MIN):.0%}"
                        for s in np.unique(sigma[b]))
        ok = (cls == c) & (sigma == 0) & ~np.isnan(flag)
        text.append(f"- raw_ratio flag, {c}: smoothed scans caught {hit}; raw scans flagged wrongly "
                    f"{np.mean(flag[ok] < RAW_RATIO_MIN):.1%} of {int(ok.sum())} (raw values {flag[ok].min():.2g} to "
                    f"{flag[ok].max():.2g})")
    return text


def rank(rows: list[dict], candidates: dict) -> tuple[list[dict], str]:
    """Rank `candidates` (name -> +1 larger = worse, -1 larger = better) on the rows of a sweep.

    Returns (records for ranking.csv, markdown text). Records: candidate, sign, cls, target, scope ("all",
    "axis:<label>", "check:gains|smooth|common", "snr", "calib"), stat, value, n, verdict, detail.
    """
    if not rows:
        return [], "no rows\n"

    def num(name: str) -> np.ndarray:
        out = np.full(len(rows), math.nan)
        for i, row in enumerate(rows):
            try:
                out[i] = float(row.get(name, ""))
            except (TypeError, ValueError):
                pass
        return out

    cls_col = np.array([row["cls"] for row in rows])
    labels = [row["labels"].split("|") for row in rows]
    all_labels = [x for x in dict.fromkeys(label for ls in labels for label in ls) if x != "baseline"]
    has = {label: np.array([label in ls for ls in labels]) for label in all_labels}
    none = np.zeros(len(rows), dtype=bool)
    plain = ~(num("smooth_px") > 0)
    classes = [c for c in CLASSES if np.any(cls_col == c)]
    scopes = {c: cls_col == c for c in classes}
    scopes["all"] = np.ones(len(rows), dtype=bool)
    targets = {t: num(t) for t in TARGETS + EXTRA_TARGETS if any(row.get(t) for row in rows)}
    main = targets.get(TARGETS[0], np.full(len(rows), math.nan))
    true_snr = num("true_snr")
    records: list[dict] = []

    def rec(candidate, sign, cls, target, scope, stat, value, n="", verdict="", detail=""):
        records.append({"candidate": candidate, "sign": sign, "cls": cls, "target": target, "scope": scope,
                        "stat": stat, "value": value, "n": n, "verdict": verdict, "detail": detail})

    def snr_accuracy(name: str, values: np.ndarray, sign) -> dict:
        kind = SNR_LIKE.get(name, "snr")
        says = values >= 0.5 if kind == "flag" else values < 1.0
        out = {}
        for cls, in_cls in scopes.items():
            ok = in_cls & plain & ~np.isnan(values) & ~np.isnan(true_snr)
            if not ok.any():
                continue
            acc = float(np.mean(says[ok] == (true_snr[ok] < 1.0)))
            n_noise = int(np.sum(true_snr[ok] < 1.0))
            out[cls] = (acc, int(ok.sum()), n_noise)
            rec(name, sign, cls, "true_snr", "snr", "accuracy_snr_below_1", acc, int(ok.sum()),
                detail=f"{n_noise} of {int(ok.sum())} rows have true_snr < 1")
        return out

    table = []
    for name, sign in candidates.items():
        raw = num(name)
        cand = float(sign) * raw
        entry = {"name": name, "sign": int(sign), "missing": bool(np.isnan(raw).all())}
        for cls, in_cls in scopes.items():
            for target, truth in targets.items():
                rho, n = _spearman(cand[in_cls & plain], truth[in_cls & plain])
                rec(name, sign, cls, target, "all", "spearman", rho, n)
                entry[("rho", cls, target)] = rho
                for label in all_labels:
                    sel = in_cls & has[label] & (plain if not label.startswith("smooth") else True)
                    rho, n = _spearman(cand[sel], truth[sel])
                    rec(name, sign, cls, target, f"axis:{label}", "spearman", rho, n)
                    entry[("rho", cls, target, label)] = rho
        for cls in classes:
            in_cls = scopes[cls]
            verdict, detail = _check_gains(num("Ki"), in_cls & plain & has.get("Ki", none), main, cand)
            rec(name, sign, cls, TARGETS[0], "check:gains", "verdict", "", verdict=verdict, detail=detail)
            entry[("gains", cls)] = verdict
            verdict, detail, gain = _check_smooth(num("smooth_px"), in_cls & has.get("smooth", none), main, cand)
            rec(name, sign, cls, TARGETS[0], "check:smooth", "max_relative_gain", gain, verdict=verdict, detail=detail)
            entry[("smooth", cls)] = verdict + ("" if math.isnan(gain) else f" {100 * gain:+.0f}%")
            used = [axis for axis in COMMON_AXES if _truth_span(num(AXIS_PARAM[axis]), in_cls & plain &
                                                                has.get(axis, none), main) >= MIN_TRUTH_SPAN]
            rhos = [entry.get(("rho", cls, TARGETS[0], axis), math.nan) for axis in used]
            low = math.nan if not rhos or any(math.isnan(r) for r in rhos) else min(rhos)
            verdict = "n/a" if math.isnan(low) else ("pass" if low >= COMMON_MIN_RHO else "FAIL")
            detail = ", ".join([f"{axis} {_fmt(r)}" for axis, r in zip(used, rhos)]
                               + [f"{axis} skipped (truth does not move)" for axis in COMMON_AXES if axis not in used])
            rec(name, sign, cls, TARGETS[0], "check:common", "min_spearman", low, verdict=verdict, detail=detail)
            entry[("common", cls)] = verdict + ("" if math.isnan(low) else f" {low:.2f}")
        if name in SNR_LIKE or name.startswith("snr"):
            entry["snr"] = snr_accuracy(name, raw, sign)
        table.append(entry)
    extra_snr = {name: snr_accuracy(name, num(name), "") for name in SNR_LIKE
                 if name not in candidates and any(name in row for row in rows)}

    calib = {}
    for name in CALIBRATED:
        est = num(name)
        for cls in classes:
            ok = scopes[cls] & plain & ~np.isnan(est) & (main > 0)
            if ok.any():
                dev = np.abs(est[ok] / main[ok] - 1.0)
                calib[(name, cls)] = (float(np.median(dev)), float(np.percentile(dev, 90)), int(ok.sum()))
                rec(name, "", cls, TARGETS[0], "calib", "median_abs_rel_dev", calib[(name, cls)][0], int(ok.sum()))
                rec(name, "", cls, TARGETS[0], "calib", "p90_abs_rel_dev", calib[(name, cls)][1], int(ok.sum()))

    # ---- text ------------------------------------------------------------------------------------------------
    order = ("rho", classes[0], TARGETS[0])
    table.sort(key=lambda e: -math.inf if math.isnan(e.get(order, math.nan)) else e[order], reverse=True)
    short = {"silicon": "si", "structured": "st"}
    head = ["candidate", "sign"]
    for target, tag in zip(TARGETS, ("plane", "lines")):
        head += [f"rho {tag} {short[c]}" for c in classes]
    for check in ("gains", "smooth", "common"):
        head += [f"{check} {short[c]}" for c in classes]
    head.append("SNR<1 acc " + "/".join(short[c] for c in classes))
    body = []
    for e in table:
        line = [e["name"] + (" (missing)" if e["missing"] else ""), f"{e['sign']:+d}"]
        for target in TARGETS:
            line += [_fmt(e.get(("rho", c, target), math.nan)) for c in classes]
        for check in ("gains", "smooth", "common"):
            line += [e[(check, c)] for c in classes]
        line.append("/".join(_fmt(e["snr"][c][0]) if c in e["snr"] else "-" for c in classes) if "snr" in e else "-")
        body.append(line)
    widths = [max(len(head[i]), *(len(b[i]) for b in body)) if body else len(head[i]) for i in range(len(head))]
    md = ["| " + " | ".join(h.ljust(w) for h, w in zip(head, widths)) + " |",
          "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    md += ["| " + " | ".join(v.ljust(w) for v, w in zip(b, widths)) + " |" for b in body]

    n_cheat = int(np.sum(~plain))
    shas = sorted({row.get("metrics_sha", "") for row in rows})
    sources = sorted({f"{row['cls']}: {row.get('surface_source', '?')}" for row in rows})
    text = [f"# Metric bench ranking ({time.strftime('%Y-%m-%d %H:%M')})", "",
            f"{len(rows)} rows ({', '.join(f'{int(np.sum(scopes[c]))} {c}' for c in classes)}), {n_cheat} of them "
            f"smoothed (left out of rho). Metrics module version(s): {', '.join(shas)}. Surfaces: {'; '.join(sources)}.",
            "Sign applied (larger = worse image). rho = Spearman against the true error after plane removal "
            "(plane) and after per-line mean removal (lines), all rows without smoothing; si = silicon, "
            "st = structured. Checks: see the module docstring of `copilot.quality.bench`; smooth shows the "
            "candidate's largest gain where the truth got worse, common the lowest rho of "
            f"{' / '.join(COMMON_AXES)}.", "",
            "The main score `err_est_nolines_nm` shows FAIL under smooth and common by design: smoothing after the scan "
            "is caught by the separate raw-data check (`raw_ratio`), and line offsets are reported as a separate "
            "number (line wander), so this candidate does not cover them.", ""] + md + [""]

    text.append("Estimate in nm against the truth, |estimate / true_err_ideal_plane_nm - 1|, median / 90th percentile:")
    text += [f"- {name}, {cls}: {m:.2f} / {p90:.2f} ({n} rows)" for (name, cls), (m, p90, n) in calib.items()] or ["- none"]
    snr_lines = [(e["name"], e["snr"]) for e in table if "snr" in e] + list(extra_snr.items())
    text += ["", "Says SNR < 1 against true_snr < 1 (accuracy; rows; rows that truly are below 1):"]
    text += [f"- {name}, {cls}: {acc:.2f}; {n}; {k}" for name, res in snr_lines for cls, (acc, n, k) in res.items()] \
        or ["- none"]

    text += ["", f"Truth ({TARGETS[0]}, nm, mean over seeds) at each level of an axis; an axis along which it does "
                 "not move cannot rank anything:"]
    for label in all_labels:
        param = AXIS_PARAM.get(label.split("@")[0])
        if param is None:
            continue
        for cls in classes:
            levels, (t,) = _level_means(num(param), scopes[cls] & has[label], main)
            if levels.size:
                span = np.nanmax(t) / np.nanmin(t) if np.nanmin(t) > 0 else math.inf
                text.append(f"- {label}, {cls} ({param}): " + ", ".join(f"{v:g}: {x:.3g}" for v, x in zip(levels, t))
                            + f"  (max / min {span:.2f})")
    text += _attack_report(rows, num)
    own = num("bench_err_plane_nm")
    ok = ~np.isnan(own) & (main > 0)
    if ok.any():
        ratio = own[ok] / main[ok]
        text += ["", f"Cross-check of the truth: bench_err_plane_nm / {TARGETS[0]} median {np.median(ratio):.3f}, "
                     f"range {ratio.min():.3f} to {ratio.max():.3f} ({int(ok.sum())} rows)."]
    sig = num("bench_sigma_tr_nm")
    base = np.array(["baseline" in ls for ls in labels])
    for cls in classes:
        sel = base & scopes[cls] & ~np.isnan(sig)
        if sel.any():
            text.append(f"Baseline {cls}: trace/retrace sigma {1e3 * np.mean(sig[sel]):.1f} pm, true error "
                        f"{1e3 * np.nanmean(main[sel]):.1f} pm, true_snr {np.nanmean(true_snr[sel]):.2f} "
                        f"({int(sel.sum())} rows).")
    return records, "\n".join(text) + "\n"


def _write_ranking(out_dir: Path, metrics_name: str, log: Log) -> None:
    rows = read_rows(out_dir / "rows.csv")[1]
    if not rows:
        log("no rows to rank")
        return
    mod, _ = _metrics(metrics_name)
    records, text = rank(rows, dict(mod.CANDIDATES))
    with open(out_dir / "ranking.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(records[0]) if records else ["candidate"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (out_dir / "ranking.md").write_text(text, encoding="utf-8")
    log(f"ranking of {len(rows)} rows written to {out_dir / 'ranking.md'} and ranking.csv")
    print()
    print(text, flush=True)


# ----------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m copilot.quality.bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--sweep", choices=("tiny", "small", "attack", "full"), default="small")
    ap.add_argument("--seeds", type=int, default=None, help="number of seeds (default 1 / 2 / 5 / 5)")
    ap.add_argument("--first-seed", type=int, default=1, help="first seed (default 1)")
    ap.add_argument("--out", help="results folder (default: $COPILOT_DATA_ROOT/q_bench); never inside the repo")
    ap.add_argument("--workers", type=int, default=4, help="worker processes (0 or 1: run in this process)")
    ap.add_argument("--budget-min", type=float, default=0.0, help="stop submitting runs after this many minutes")
    ap.add_argument("--limit", type=int, default=None, help="at most this many new runs (for tests)")
    ap.add_argument("--keep", type=int, default=0, help="store the arrays of the first N new scans per axis (.npz)")
    ap.add_argument("--no-resume", action="store_true", help="set the existing rows.csv aside and start over")
    ap.add_argument("--rank-only", action="store_true", help="recompute the ranking from the existing rows.csv")
    ap.add_argument("--dry-run", action="store_true", help="print the size of the plan and exit")
    ap.add_argument("--log-every", type=int, default=20, help="progress line every N rows")
    ap.add_argument("--metrics", default=DEFAULT_METRICS, help="module with analyse, truth and CANDIDATES")
    args = ap.parse_args(argv)
    args.log_every = max(1, args.log_every)

    if args.dry_run:
        runs = plan(args.sweep, args.seeds, args.first_seed)
        count: dict[str, int] = {}
        for run in runs:
            for label in run["labels"]:
                count[label] = count.get(label, 0) + 1
        print(f"sweep {args.sweep}: {len(runs)} runs; per label: " + ", ".join(f"{k} {v}" for k, v in count.items()))
        return 0

    root = args.out or (os.path.join(os.environ["COPILOT_DATA_ROOT"], "q_bench")
                        if os.environ.get("COPILOT_DATA_ROOT") else None)
    if not root:
        ap.error("give --out DIR or set COPILOT_DATA_ROOT (results are not written into the repo)")
    out_dir = Path(root).resolve() / args.sweep
    repo = Path(__file__).resolve().parents[2]
    if out_dir == repo or repo in out_dir.parents:
        ap.error(f"the results folder {out_dir} is inside the repo; choose one outside")
    out_dir.mkdir(parents=True, exist_ok=True)

    log = Log(out_dir / "log.txt")
    failed = 0
    try:
        if not args.rank_only:
            failed = _run_sweep(args, out_dir, log)
        _write_ranking(out_dir, args.metrics, log)
    finally:
        log.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

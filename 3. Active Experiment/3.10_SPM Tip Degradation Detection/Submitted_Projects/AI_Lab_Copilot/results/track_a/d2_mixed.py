"""Night job: retrain the tip-event detector on scans from mixed recorders (official simulator and track B's loop).

Run from the repo root (resumable: every stage whose output exists is skipped):
    F:/Anaconda/envs/microhack/python.exe results/track_a/d2_mixed.py --hours 8 --workers 8
    ... --detach           the same as its own hidden process that outlives this session; output in d2/out.log. The same
                           command again continues after a stop, and does nothing while a run is alive (d2/lock)
    ... --smoke            the whole chain at a tiny size, own lists and folder (d2_smoke), on a copy of the track page
    ... --check            self-check of recorders, truth, levels and file format
    ... --check-fit        the fit step without mixed scans must reproduce model_v1 (about 2 min, 4 GB)
    ... --bench 4          seconds per scan and recorder, 4 scans each, with --workers processes
    ... --summary          only rewrite summary.md

Scans: surface, tip and class as in `copilot.official.datasets` (analytic and sparse kinds, 1 and 5 nm/px; of 8 scans
3 are clean, 2 double tips, 1 each blunting, fracture, debris). Each is recorded by one recorder drawn from its seed:
  official        the official simulator with its own confounder ranges (bit-identical to `datasets.generate`)
  official_wide   the same, white noise and line offsets log-uniform from a tenth of the official lower limit
  loop            track B's feedback loop at constant speed: noise strength and line rate varied
  loop_conf       the same plus the official additive confounders
For the loop recorders the label's `confounders` apply only to loop_conf, and never its parachute term.

Stages: 1 lists (measurements per line, no images), 2 fits (CANDIDATES), 3 choice on the choosing lists, 4 final
list and official val, once, for the chosen model next to model_v1, 5 summary.md, 6 verdict1.json and verdict1.md, whose
text goes into the track page after the line with MARKER (nothing else there is touched; nothing is committed), 7 the
second retraining (d4_second.py, a process of its own, loaded only then; not without the inserted verdict).
Output: <data>/d2/. --hours is the limit for stages 1 to 6, --second-hours for stage 7; HARD_H later the run is killed.
Stage 1 ends when all chunks exist or when only RESERVE_H of the budget is left; then `lists.json` freezes the lists.
To add scans later: delete lists.json, model_*.npz, scores_*.npz, choice.json, final.json and verdict1.*, start again.
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")  # inherited by the workers

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Iterator

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.official import datasets, scoring  # first: sets the DLL folder

import numpy as np
import psutil

import n1_refit_ci as n1
from copilot.control.false_alarms import confounders_of
from copilot.detect import tip_event as te
from copilot.detect import train
from copilot.features import build
from copilot.features.lines import FEATURES
from copilot.official.sparse import SPARSE_KINDS
from copilot.sim.afm_sim import AFMSim, LoopParams, NoiseParams

# ---------------------------------------------------------------- settings

RECORDERS = ("official", "official_wide", "loop", "loop_conf")
EVEN = (0.25, 0.25, 0.25, 0.25)
TRAIN_SHARE = (0.1, 0.3, 0.3, 0.3)  # the present training set already holds 11250 scans of recorder "official"
CLASSES = (0, 1, 0, 3, 2, 0, 3, 4)
SIZES = {"mix_train": 16000, "mix_choose": 3200, "mix_level": 2400, "mix_final": 3200,
         "mix_final2": 3200}  # the last one is built by d4_second.py only
SMOKE_SIZES = {"smoke_train": 48, "smoke_choose": 32, "smoke_level": 16, "smoke_final": 32,
               "smoke_final2": 32}
BASES = {"mix_train": 10_000_000, "mix_choose": 11_000_000, "mix_level": 12_000_000, "mix_final": 13_000_000,
         "mix_final2": 14_000_000, "smoke_final2": 19_400_000, "smoke_train": 19_000_000, "smoke_choose": 19_100_000, "smoke_level": 19_200_000, "smoke_final": 19_300_000}
RESERVED = ((7_000_000, 7_100_000), (8_000_000, 8_100_000), (400, 424))

# One entry per candidate. double: weight of double-tip scans (detection and class rows); flat: `flat_weights` of
# e1_flat_prior.py on the detection rows; hide: features hidden from the detection trees; trees: detection trees;
# features: key of FEATURE_SETS.
CANDIDATES: dict[str, dict] = {
    "A": dict(double=1.0, flat=False, hide=[], trees=300, features="v1"),
    "B": dict(double=2.0, flat=False, hide=[], trees=300, features="v1"),
    "C": dict(double=1.0, flat=False, hide=[], trees=600, features="v1"),
}
# name -> (feature names, function(measurements of one scan, px) -> rows). A longer list goes in here; the model file
# then carries its names, and `tip_event` must learn the same features before it can load that file.
FEATURE_SETS = {"v1": (te.NAMES, te.temporal_scan)}

ROW_LIMIT = 3_200_000   # detection rows; the mixed scans are thinned to stay below (about 6 GB peak)
RESERVE_H = 0.75        # hours kept for stages 2 to 5
MIN_FREE_GB = 4.0       # stage 1 stops when the drive has less
MAX_OUT_GB = 2.8
OFFICIAL_TUNE = ("tune", "tune_sparse")
COST_SLACK = 1.05
RULE_NOTE = ("Rule changed on 2026-12-15, before any result existed: the 5 % cost condition on `tune` and on `tune_sparse` must "
             "hold at both levels, the common one and the one set from official clean scans only.")
OUT = build.DATA / "d2"
LIST_DIR = OUT / "lists"
ROLES = ("train", "choose", "level", "final")
LISTS = {r: f"mix_{r}" for r in ROLES}  # role -> list name
MODELS = {"v1": REPO / "copilot" / "detect" / "model_v1.npz"}  # models that are not in OUT
REFERENCE = "v1"           # the candidates are compared with this one
PAGE, MARKER = REPO / "knowledge_base" / "plans" / "track-a-tip.md", "<!-- d2-verdict-1 -->"
HARD_H = 0.75              # hours after the limit at which a hanging run is killed
MODEL_V2 = REPO / "copilot" / "detect" / "model_v2.npz"  # a winner of the first retraining is copied here
SECOND = Path(__file__).with_name("d4_second.py")
CHUNK = 160             # class x pixel size x kind is balanced over 160 entries
OLD_LIMIT: int | None = None  # smoke: only the first scans of the existing lists
TREE_DIVISOR = 1        # smoke: fewer trees
_MODEL: dict = {}


def register() -> None:
    """Add the mixed lists to `datasets.LISTS` (also runs in every worker, on import)."""
    surfaces, _, _ = datasets._sim(fast=False)
    for name, n in {**SIZES, **SMOKE_SIZES}.items():
        datasets.LISTS.setdefault(name, {"base": BASES[name], "n": n, "kinds": (*surfaces.SURFACE_KINDS, *SPARSE_KINDS),
                                         "classes": (0,) if name.endswith("level") else CLASSES})


register()


def use_smoke() -> None:
    """Switch to the tiny size and its own folder (main process only: workers get everything through their jobs)."""
    global OUT, LIST_DIR, LISTS, CHUNK, OLD_LIMIT, TREE_DIVISOR, PAGE, MODEL_V2
    OUT, CHUNK, OLD_LIMIT, TREE_DIVISOR = build.DATA / "d2_smoke", 16, 200, 10
    LIST_DIR, LISTS = OUT / "lists", {r: f"smoke_{r}" for r in ROLES}
    OUT.mkdir(parents=True, exist_ok=True)
    copy = OUT / PAGE.name
    if not copy.exists():
        shutil.copyfile(PAGE, copy)
    PAGE, MODEL_V2 = copy, OUT / MODEL_V2.name


def log(text: str) -> None:
    """Print and append to d2.log with a timestamp."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
    print(line, flush=True)
    with open(OUT / "d2.log", "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def write_json(path: Path, data: dict) -> None:
    """JSON, atomically."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(partial, path)


# ---------------------------------------------------------------- recorders

def make_label(name: str, i: int) -> dict:
    """`datasets.label` plus the recorder and its settings, all drawn from the seed."""
    lab = datasets.label(name, i)
    rng = np.random.Generator(np.random.PCG64([lab["seed"], 1010]))

    def log_uniform(lo: float, hi: float) -> float:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    recorder = RECORDERS[int(rng.choice(4, p=TRAIN_SHARE if name.endswith("train") else EVEN))]
    lab["recorder"] = recorder
    if recorder == "official_wide":  # official ranges: 0.02-0.15 and 0.03-0.3 nm, uniform
        lab["confounders"] = {**lab["confounders"], "sensor_noise_nm": log_uniform(0.002, 0.15),
                              "line_noise_nm": log_uniform(0.003, 0.3)}
    elif recorder != "official":
        lab["line_rate_hz"] = log_uniform(0.7, 8.0)  # official: 1 (5 nm/px), 1.5-2.5 (1 nm/px)
        strength, d = log_uniform(0.25, 4.0), NoiseParams()
        part = [strength * log_uniform(0.5, 2.0) for _ in range(4)]
        lab["loop_noise"] = {
            "sensor_pm_rthz": d.sensor_pm_rthz * part[0], "readout_nm": d.readout_nm * part[1],
            "vibration": [[a * part[2], f, None] for a, f, _ in d.vibration],  # phase from the scan seed
            "flicker_nm": d.flicker_nm * part[3], "drift_nm_s": d.drift_nm_s * float(rng.uniform(-3, 3))}
    return lab


def loop_record(ideal: np.ndarray, px: float, seed: int, rate: float, noise: NoiseParams) -> np.ndarray:
    """Track B's loop at constant speed: heights (2, n_lines, n_px); equals `false_alarms.record` with ConstantSpeed."""
    out = AFMSim(LoopParams(), noise).scan_image(ideal, pixel_size_nm=px, line_rate_hz=rate, scan_seed=seed)
    return np.stack([out["height_trace"], out["height_retrace"]])


def record_scan(lab: dict, scan: dict) -> tuple[np.ndarray, np.ndarray]:
    """(trace, retrace), float32, of the label's recorder."""
    if lab["recorder"].startswith("official"):
        return scan["height_trace"], scan["height_retrace"]
    h = loop_record(scan["ideal"], float(lab["pixel_size_nm"]), int(lab["seed"]), lab["line_rate_hz"],
                    NoiseParams(**lab["loop_noise"]))
    if lab["recorder"] == "loop_conf":
        h = h + confounders_of(lab, scan)
    return tuple(h.astype(np.float32))


def measure(job: tuple[str, int]) -> tuple | str:
    """(features, vis, label, seconds) of one scan, or the error text: one bad scan must not end the night."""
    t0 = time.perf_counter()
    try:
        feats, vis, lab = build.measure_entry(job, make_label, record_scan)
        if not (np.isfinite(feats).all() and np.isfinite(vis).all()):
            raise ValueError("measurements are not finite")
    except Exception as exc:
        return f"{job[0]} {job[1]}: {type(exc).__name__}: {exc}"
    return feats, vis, lab, time.perf_counter() - t0


# ---------------------------------------------------------------- stage 1: lists

def chunk_files(name: str) -> list[Path]:
    """Finished chunks of a list, in entry order: ours from OUT, the existing ones from the shared features."""
    folder = LIST_DIR if name in BASES else build.DATA / "features"
    files = sorted(folder.glob(f"{name}_[0-9]*.npz"))
    if not files:
        raise FileNotFoundError(f"no chunks of list {name} in {folder}")
    return files


def plan() -> list[tuple[str, int]]:
    """All chunks (list, first entry); the lists advance at the same relative pace, so an early stop keeps the mix."""
    jobs = []
    for name in LISTS.values():
        firsts = range(0, datasets.LISTS[name]["n"], CHUNK)
        jobs += [((k + 0.5) / len(firsts), name, first) for k, first in enumerate(firsts)]
    return [(name, first) for _, name, first in sorted(jobs)]


def build_lists(workers: int, deadline: float) -> bool:
    """Measure the missing chunks until the deadline; True if all exist."""
    folder = LIST_DIR
    folder.mkdir(exist_ok=True)
    todo = deque(c for c in plan() if not (folder / f"{c[0]}_{c[1]:05d}.npz").exists())
    log(f"stage 1: {len(todo)} of {len(plan())} chunks to build, {workers} workers")
    running, wall, last, built = deque(), 0.0, time.time(), 0
    with ProcessPoolExecutor(workers) as pool:
        while todo or running:
            while todo and len(running) < 2:  # two in flight: no idle workers at a chunk border
                used = sum(f.stat().st_size for f in folder.iterdir()) / 2**30
                free = shutil.disk_usage(folder).free / 2**30
                if time.time() + 1.2 * wall * (len(running) + 1) > deadline or free < MIN_FREE_GB or used > MAX_OUT_GB:
                    log(f"stage 1: stop, {len(todo)} chunks not started (time, or drive: {free:.1f} GB free, {used:.2f} GB used)")
                    todo.clear()
                    break
                name, first = todo.popleft()
                stop = min(first + CHUNK, datasets.LISTS[name]["n"])
                running.append((name, first, [pool.submit(measure, (name, i)) for i in range(first, stop)]))
            if not running:
                break
            name, first, futures = running.popleft()
            done = [f.result() for f in futures]
            for text in (d for d in done if isinstance(d, str)):
                log(f"scan FAILED: {text}")
            done = [d for d in done if not isinstance(d, str)]
            if done:
                n1.save(folder / f"{name}_{first:05d}.npz", features=np.stack([d[0] for d in done]),
                        vis=np.stack([d[1] for d in done]), labels=json.dumps([d[2] for d in done]),
                        names=json.dumps(FEATURES), seconds=np.array([d[3] for d in done]))
            built += 1
            wall, last = time.time() - last, time.time()
            per = {r: [d[3] for d in done if d[2]["recorder"] == r] for r in RECORDERS}
            log(f"{name}_{first:05d}: {len(done)} scans, {wall:.0f} s; seconds per scan "
                + ", ".join(f"{r} {np.mean(s):.1f}" for r, s in per.items() if s))
    return all((folder / f"{n}_{f:05d}.npz").exists() for n, f in plan())


def stage_lists(workers: int, deadline: float) -> bool:
    """Stage 1. True when the lists are frozen (complete, or stopped by the budget with every list started)."""
    marker = OUT / "lists.json"
    if marker.exists():
        log("stage 1: lists.json exists, skipped")
        return True
    for attempt in range(4):
        try:
            complete = build_lists(workers, deadline)
            break
        except BrokenProcessPool:
            log(f"stage 1: a worker died (attempt {attempt + 1} of 4)\n{traceback.format_exc()}")
    else:
        complete = False
    counts = {}
    for role, name in LISTS.items():
        files = list(LIST_DIR.glob(f"{name}_[0-9]*.npz"))
        counts[name] = sum(len(lab) for _, _, lab in read_chunks(name)) if files else 0
    if not all(counts.values()):
        log(f"stage 1: not every list has a chunk ({counts}); start again with more --hours")
        return False
    seconds = {r: [] for r in RECORDERS}
    for name in LISTS.values():
        for f in chunk_files(name):
            with np.load(f) as a:
                for lab, s in zip(json.loads(str(a["labels"])), a["seconds"]):
                    seconds[lab["recorder"]].append(float(s))
    write_json(marker, {"complete": complete, "scans": counts, "planned": {n: datasets.LISTS[n]["n"] for n in counts},
                        "seconds_per_scan": {r: float(np.mean(s)) if s else None for r, s in seconds.items()}})
    log(f"stage 1: lists frozen, complete {complete}, {counts}")
    return True


def read_chunks(name: str, stop: int | None = None) -> Iterator[tuple[np.ndarray, np.ndarray, list[dict]]]:
    """(features, vis, labels) chunk by chunk, at most the first `stop` scans."""
    left = np.inf if stop is None else stop
    for f in chunk_files(name):
        if left <= 0:
            return
        with np.load(f) as a:
            if tuple(json.loads(str(a["names"]))) != FEATURES:
                raise ValueError(f"{f.name} was built with other features")
            labels = json.loads(str(a["labels"]))
            n = int(min(left, len(labels)))
            yield a["features"][:n], a["vis"][:n], labels[:n]
            left -= n


def load_set(name: str) -> tuple[np.ndarray, list[dict]]:
    """Measurements and labels of a scoring list; of the existing clean lists only the half never used for fitting."""
    F, labels = [], []
    stop = None if name in BASES else OLD_LIMIT
    for f, _, lab in read_chunks(name, stop):
        F.append(f), labels.extend(lab)
    F = np.concatenate(F)
    half = len(labels) // 2 if name in train.CLEAN_LISTS else 0
    return F[half:], labels[half:]


# ---------------------------------------------------------------- stage 2: fits

def training_rows(features: str, mixed: bool = True) -> dict:
    """Detection and class rows of the present training set (as `train._data` + `train._rows`) plus the mixed list.

    The detection rows go straight into the float64 array scikit-learn works on: one copy instead of three.
    """
    names, temporal = FEATURE_SETS[features]
    parts = [(name, OLD_LIMIT) for name in train.FIT_LISTS]
    for name in train.CLEAN_LISTS:
        n = OLD_LIMIT or sum(len(lab) for _, _, lab in read_chunks(name))
        parts.append((name, n // 2))
    sizes = [sum(len(lab) for _, _, lab in read_chunks(*p)) for p in parts]
    span = datasets.N - te.FIRST_LINE
    step, n_old, n_mix = 6, sum(sizes), 0
    if mixed:
        n_mix = sum(len(lab) for _, _, lab in read_chunks(LISTS["train"]))
        parts.append((LISTS["train"], None))
        while n_old * span / 6 + n_mix * span / step > ROW_LIMIT:
            step += 1
    cap = n_old * (span // 6 + 1) + n_mix * (span // step + 1)
    X = np.empty((cap, len(names)))
    y, cls, Xc, yc, n, k = np.empty(cap, bool), np.empty(cap, np.int8), [], [], 0, 0
    for name, stop in parts:
        s = step if name in BASES else 6
        for F, vis, labels in read_chunks(name, stop):
            for i, lab in enumerate(labels):  # k counts over all lists: the row phase of train._rows
                xd, yd, xc, c = train._rows(F[i:i + 1], vis[i:i + 1], [lab], k, s, temporal)
                m = n + len(yd)
                X[n:m], y[n:m], cls[n:m] = xd, yd, lab["degradation_class"]
                Xc.append(xc), yc.append(c)
                n, k = m, k + 1
    assert n <= cap
    log(f"training rows: {n} detection ({y[:n].mean():.2f} positive), {sum(map(len, yc))} class, from {n_old} present "
        f"and {n_mix} mixed scans; every 6th / {step}th line; peak {n1.peak_gb():.1f} GB")
    return {"X": X[:n], "y": y[:n], "cls": cls[:n], "Xc": np.concatenate(Xc), "yc": np.concatenate(yc), "step": step,
            "names": names}


def fit_candidate(rows: dict, spec: dict) -> dict:
    """Detection and class trees as in `train.fit`, with the weights, hidden features and tree number of `spec`."""
    X, y, names = rows["X"], rows["y"], rows["names"]
    weight = np.ones(y.size)
    if spec["flat"]:
        from e1_flat_prior import flat_weights
        weight *= flat_weights(X[:, names.index("y")], y)
    weight[rows["cls"] == 3] *= spec["double"]
    weight_c = np.where(rows["yc"] == 3, spec["double"], 1.0)
    hidden = [names.index(h) for h in spec["hide"]]
    kept = X[:, hidden].copy()
    X[:, hidden] = 0.0  # a constant column gets no split, so the detector needs no change
    trees = max(1, spec["trees"] // TREE_DIVISOR)
    try:
        det = train.fit_trees(X, y, None if (weight == 1).all() else weight, **{**train.DET_PARAMS, "max_iter": trees})
    finally:
        X[:, hidden] = kept
    assert not np.isin(det[0], hidden).any(), "a hidden feature is used"
    cls = train.fit_trees(rows["Xc"], rows["yc"], None if (weight_c == 1).all() else weight_c,
                          **{**train.CLS_PARAMS, "max_iter": max(1, train.CLS_PARAMS["max_iter"] // TREE_DIVISOR)})
    return {"det": det, "cls": cls, "smooth": te.load_model()["smooth"]}


def write_model(path: Path, model: dict, names: tuple[str, ...], spec: dict) -> None:
    """The format `tip_event.load_model` reads, plus the candidate's settings."""
    n1.save(path, names="|".join(names), smooth=model["smooth"], spec=json.dumps(spec),
            **{f"{part}_{key}": a for part in ("det", "cls") for key, a in zip(n1.KEYS, model[part])})


def read_model(name: str) -> dict:
    """A model of MODELS ("v1" is the stored one) or a candidate, with the key of its feature set."""
    path = MODELS.get(name, OUT / f"model_{name}.npz")
    with np.load(path) as a:
        features = json.loads(str(a["spec"]))["features"] if "spec" in a else "v1"
        assert tuple(str(a["names"]).split("|")) == tuple(FEATURE_SETS[features][0]), f"{path.name}: other features"
        return {"smooth": int(a["smooth"]), "features": features,
                **{part: tuple(np.ascontiguousarray(a[f"{part}_{key}"]) for key in n1.KEYS) for part in ("det", "cls")}}


def stage_fits(end: float) -> list[str]:
    """Stage 2. Fit the missing candidates; names of those that exist afterwards."""
    if (OUT / "choice.json").exists():
        log("stage 2: choice.json exists, skipped")
        return json.loads((OUT / "choice.json").read_text(encoding="utf-8"))["models"]
    todo = []
    for name, spec in CANDIDATES.items():
        path = OUT / f"model_{name}.npz"
        if path.exists():
            with np.load(path) as a:
                if json.loads(str(a["spec"])) != spec:
                    raise ValueError(f"{path} was fitted with other settings; delete it and scores_{name}.npz")
            log(f"stage 2: {path.name} exists, skipped")
        else:
            todo.append(name)
    last = 600.0
    for features in sorted({CANDIDATES[name]["features"] for name in todo}):
        rows = None
        for name in (n for n in todo if CANDIDATES[n]["features"] == features):
            if time.time() + 1.5 * last > end:
                log(f"stage 2: no time left for {name}")
                continue
            t0 = time.time()
            try:
                log(f"fit {name}: start, {psutil.virtual_memory().available / 2**30:.1f} GB RAM free, {CANDIDATES[name]}")
                rows = rows or training_rows(features)
                write_model(OUT / f"model_{name}.npz", fit_candidate(rows, CANDIDATES[name]), rows["names"],
                            CANDIDATES[name])
                log(f"fit {name}: {time.time() - t0:.0f} s, peak {n1.peak_gb():.1f} GB")
            except Exception:  # unattended: keep the other candidates
                log(f"fit {name}: FAILED\n{traceback.format_exc()}")
            last = time.time() - t0
    return [name for name in CANDIDATES if (OUT / f"model_{name}.npz").exists()]


# ---------------------------------------------------------------- scoring

def _init(model: dict) -> None:
    _MODEL.update(model)


def _score(job: tuple[np.ndarray, float]) -> tuple[np.ndarray, np.ndarray]:
    """p_deg per line and final class probabilities of one scan; `train.run` with a choice of feature set."""
    F, px = job
    X = FEATURE_SETS[_MODEL["features"]][1](F, px)
    p = te.accumulate(te.predict(X, _MODEL["det"])[:, 0], _MODEL["smooth"])
    return p, te.class_probs(p[-1], te.predict(X[-1:], _MODEL["cls"])[0])


def score_sets(tag: str, model: str, sets: dict[str, tuple], workers: int) -> dict[str, dict]:
    """name -> p (n, n_lines), final, labels of each set under one model; cached in scores_<tag>_<model>.npz."""
    path = OUT / f"scores_{tag}_{model}.npz"
    if not path.exists():
        t0, arrays = time.time(), {}
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(read_model(model),)) as pool:
            for name, (F, labels) in sets.items():
                res = list(pool.map(_score, [(f, float(lab["pixel_size_nm"])) for f, lab in zip(F, labels)], chunksize=8))
                arrays[f"{name}_p"], arrays[f"{name}_final"] = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])
        n1.save(path, **arrays)
        log(f"scored {sum(len(s[1]) for s in sets.values())} scans ({tag}) with {model} in {time.time() - t0:.0f} s")
    with np.load(path) as a:
        out = {name: {"p": a[f"{name}_p"], "final": a[f"{name}_final"], "labels": s[1]} for name, s in sets.items()}
    assert all(len(s["p"]) == len(s["labels"]) for s in out.values()), f"{path.name} belongs to other lists"
    return out


def common_level(official: np.ndarray, mixed: np.ndarray) -> float:
    """Smallest level that at most 5 % of the clean scans reach; both groups weigh one half, whatever their sizes."""
    peaks = np.r_[official, mixed]
    weight = np.r_[np.full(official.size, 0.5 / official.size), np.full(mixed.size, 0.5 / mixed.size)]
    order = np.argsort(-peaks)
    allowed = int((np.cumsum(weight[order]) <= 0.05 + 1e-12).sum())
    return float(np.nextafter(peaks[order][allowed], np.inf))


def stats(s: dict, tau: float, pick: np.ndarray | None = None) -> dict:
    """False alarms, outcomes and latency cost (missed and premature = all remaining lines) of the picked scans."""
    pick = np.ones(len(s["labels"]), bool) if pick is None else pick
    p, labels = s["p"][pick], [lab for lab, k in zip(s["labels"], pick) if k]
    on = np.array([lab["onset_line"] for lab in labels], int)
    damaged = np.array([lab["degradation_class"] > 0 for lab in labels], bool)
    hit = np.where(p[:, -1] >= tau, np.argmax(p >= tau, axis=1), -1)
    cost = np.where(hit >= on, hit - on, p.shape[1] - on)[damaged]
    return {"clean": int((~damaged).sum()), "far": float((hit[~damaged] >= 0).mean()) if (~damaged).any() else None,
            "damaged": int(damaged.sum()), "missed": int((hit[damaged] < 0).sum()),
            "premature": int((damaged & (hit >= 0) & (hit < on)).sum()),
            "median": float(np.median(cost)) if cost.size else None, "mean": float(cost.mean()) if cost.size else None}


def breakdown(s: dict, tau: float) -> dict[str, dict]:
    """`stats` of a mixed list: all, per recorder, double tips, and per recorder and pixel size."""
    get = lambda key: np.array([lab[key] for lab in s["labels"]])
    rec, double, px = get("recorder"), get("degradation_class") == 3, get("pixel_size_nm")
    out = {"all": stats(s, tau), "all, double tips": stats(s, tau, double)}
    for r in RECORDERS:
        out[r] = stats(s, tau, rec == r)
        out[f"{r}, double tips"] = stats(s, tau, (rec == r) & double)
        for size in (1.0, 5.0):
            out[f"{r}, {size:g} nm/px"] = stats(s, tau, (rec == r) & (px == size))
    return out


# ---------------------------------------------------------------- stages 3 and 4

def choosing_sets() -> dict[str, tuple]:
    """Scoring sets of stage 3."""
    return {name: load_set(name) for name in (*train.CLEAN_LISTS, LISTS["level"], *OFFICIAL_TUNE, LISTS["choose"])}


def select(reports: dict[str, dict], candidates: list[str]) -> tuple[str, dict[str, list[str]]]:
    """(chosen model, qualifying candidates) by the rule fixed before the run (RULE_NOTE).

    A candidate qualifies if its cost on each of OFFICIAL_TUNE is at most 5 % above the reference's at both levels, the
    common one ("cost") and the one from official clean scans ("strict"); chosen: the lowest mixed cost at the common one.
    """
    ok = {key: [m for m in candidates if all(reports[m][key][t] <= COST_SLACK * reports[REFERENCE][key][t]
                                             for t in OFFICIAL_TUNE)] for key in ("cost", "strict")}
    both = [m for m in ok["cost"] if m in ok["strict"]]
    return (min(both, key=lambda m: reports[m]["cost"]["mixed"]) if both else REFERENCE), {"both": both, **ok}


def stage_choice(candidates: list[str], workers: int) -> dict:
    """Stage 3. Compare on the choosing lists and write choice.json."""
    path = OUT / "choice.json"
    if path.exists():
        log("stage 3: choice.json exists, skipped")
        return json.loads(path.read_text(encoding="utf-8"))
    sets, reports = choosing_sets(), {}
    for model in dict.fromkeys(("v1", REFERENCE, *candidates)):
        res = score_sets("choose", model, sets, workers)
        official = np.concatenate([res[name]["p"][:, -1] for name in train.CLEAN_LISTS])
        level = res[LISTS["level"]]
        mixed, rec = level["p"][:, -1], np.array([lab["recorder"] for lab in level["labels"]])
        rep = {"tau": common_level(official, mixed), "tau_official": train.calibrate(official[:, None])}
        rep["level_far"] = {"official lists": float((official >= rep["tau"]).mean()),
                            **{r: float((mixed[rec == r] >= rep["tau"]).mean()) for r in RECORDERS if (rec == r).any()}}
        # "strict": level from the official kind of clean scans only. The rule uses both levels.
        for key, tau in (("cost", rep["tau"]), ("strict", rep["tau_official"])):
            tables = {**{t: stats(res[t], tau) for t in OFFICIAL_TUNE}, "mixed": breakdown(res[LISTS["choose"]], tau)}
            for t in OFFICIAL_TUNE:
                double = np.array([lab["degradation_class"] == 3 for lab in res[t]["labels"]])
                tables[f"{t}, double tips"] = stats(res[t], tau, double)
            rep[f"{key}_tables"] = tables
            rep[key] = {**{t: tables[t]["mean"] for t in OFFICIAL_TUNE}, "mixed": tables["mixed"]["all"]["mean"]}
        reports[model] = rep
        log(f"stage 3: {model} level {rep['tau']:.4f}, mean cost " + ", ".join(f"{k} {v:.1f}" for k, v in rep["cost"].items()))
    chosen, ok = select(reports, candidates)
    choice = {"chosen": chosen, "reference": REFERENCE, "qualifying": ok["both"],
              "qualifying_common": ok["cost"], "qualifying_strict": ok["strict"], "models": candidates,
              "missing": [c for c in CANDIDATES if c not in candidates], "reports": reports,
              "level_scans": {"official lists": int(official.size), "mixed": int(mixed.size)}}
    write_json(path, choice)
    log(f"stage 3: chosen {chosen} (qualifying: {ok})")
    return choice


def stage_final(choice: dict, workers: int) -> dict:
    """Stage 4, once: final mixed list and official val for the chosen model next to model_v1."""
    path = OUT / "final.json"
    if path.exists():
        log("stage 4: final.json exists, skipped")
        return json.loads(path.read_text(encoding="utf-8"))
    sets = {LISTS["final"]: load_set(LISTS["final"]), "train_clean": n1.official("train", workers),
            "val": n1.official("val", workers)}
    choosing, out = choosing_sets(), {"models": {}}
    for model in dict.fromkeys(("v1", REFERENCE, choice["chosen"])):
        res = score_sets("final", model, sets, workers)
        clean = score_sets("choose", model, choosing, workers)
        res |= {name: clean[name] for name in (*train.CLEAN_LISTS, *OFFICIAL_TUNE)}
        levels = n1.taus(res)
        levels["pooled"] = choice["reports"][model]["tau"]
        out["models"][model] = {
            "taus": levels, "val": {c: n1.numbers(res["val"], levels[c]) for c in n1.CASES},
            "mixed": {c: breakdown(res[LISTS["final"]], levels[c]) for c in ("pooled", "case1", "case2")},
            "tune": {f"{t}, {c}": stats(res[t], levels[c]) for t in OFFICIAL_TUNE for c in ("case1", "case2")}}
        log(f"stage 4: {model} levels {levels}; val {out['models'][model]['val']}")
    refits = [n1.read_report(n1.OUT / f"phase_{k}.npz") for k in range(6)]
    got = out["models"][choice["chosen"]]["val"]
    out["refit_range"] = {c: {m: [min(r["val"][c][m] for r in refits), max(r["val"][c][m] for r in refits)]
                              for m in refits[0]["val"][c]} for c in n1.CASES[:2]}
    out["verdict"] = {c: "worse" if any(got[c][m] > out["refit_range"][c][m][1] for m in ("missed", "lat_mean"))
                      else "not worse" for c in n1.CASES[:2]}
    if OLD_LIMIT is None:
        stored = n1.read_report(n1.OUT / "stored.npz")["val"]
        out["v1_equals_n1"] = all(np.isclose(out["models"]["v1"]["val"][c][m], stored[c][m]) for c in n1.CASES for m in stored[c])
    write_json(path, out)
    log(f"stage 4: verdict against val {out['verdict']}")
    return out


# ---------------------------------------------------------------- stage 5: summary

def _row(name: str, s: dict) -> str:
    f = lambda v, form: "-" if v is None else format(v, form)
    return (f"| {name} | {f(None if s['far'] is None else 100 * s['far'], '.1f')} ({s['clean']}) | {s['missed']} | "
            f"{s['premature']} | {s['damaged']} | {f(s['median'], '.1f')} | {f(s['mean'], '.1f')} |")


HEAD = ["", "| Scans | false alarms % (clean scans) | missed | premature | damaged | latency median | latency mean |",
        "|---|---|---|---|---|---|---|"]


def summary() -> None:
    """Write summary.md from lists.json, choice.json and final.json (those that exist)."""
    read = lambda n: json.loads((OUT / n).read_text(encoding="utf-8")) if (OUT / n).exists() else None
    lists, choice, final = read("lists.json"), read("choice.json"), read("final.json")
    out = ["# Track A: detector retrained on mixed recorders (d2)", "",
           f"Written {time.strftime('%Y-%m-%d %H:%M')} by `results/track_a/d2_mixed.py`. Latency in lines; missed and premature "
           "alarms cost all remaining lines, as the organisers count."]
    if OLD_LIMIT is not None:
        out += ["", "**Smoke test: tiny lists and few trees. The numbers mean nothing.**"]
    if choice and final:
        chosen = choice["chosen"]
        out += ["", f"**Chosen: {f'{REFERENCE}, the reference (no candidate qualifies)' if chosen == REFERENCE else f'model_{chosen}.npz'}. Against official "
                "val: " + ", ".join(f"{c} {v}" for c, v in final["verdict"].items()) + ".** \"Worse\" = missed or mean latency "
                "above the range of the six refits of n1."]
    if lists:
        out += ["", "## Scans", "", "| List | scans | planned |", "|---|---|---|"]
        out += [f"| {n} | {k} | {lists['planned'][n]} |" for n, k in lists["scans"].items()]
        out += ["", "Seconds per scan and worker: " + ", ".join(f"{r} {s:.1f}" for r, s in lists["seconds_per_scan"].items() if s)]
    out += ["", "## Candidates", "", "| Model | double-tip weight | flat prior weights | hidden features | detection trees |",
            "|---|---|---|---|---|"]
    out += [f"| {n} | {s['double']:g} | {s['flat']} | {', '.join(s['hide']) or '-'} | {s['trees'] // TREE_DIVISOR} |"
            for n, s in CANDIDATES.items()]
    if choice:
        reports = choice["reports"]
        out += ["", "## Choice", "", "Level per model: the smallest at which at most 5 % of the clean level-setting scans alarm, "
                f"where the held-back official lists ({choice['level_scans']['official lists']} scans) and the mixed level list "
                f"({choice['level_scans']['mixed']} scans) weigh one half each.", "",
                f"Rule: mean latency on `tune` and on `tune_sparse`, each, at most 5 % above that of {REFERENCE}; of those, the lowest mean "
                f"latency on the mixed choosing list. {RULE_NOTE} Qualifying at both: {', '.join(choice['qualifying']) or 'none'}; at the "
                f"common level {', '.join(choice['qualifying_common']) or 'none'}, at the official one "
                f"{', '.join(choice['qualifying_strict']) or 'none'}.", "",
                "| Model | level | mean latency tune | tune_sparse | mixed | false alarms % on the level scans |", "|---|---|---|---|---|---|"]
        out += [f"| {m} | {r['tau']:.4f} | {r['cost']['tune']:.1f} | {r['cost']['tune_sparse']:.1f} | {r['cost']['mixed']:.1f} | "
                + ", ".join(f"{k} {100 * v:.1f}" for k, v in r["level_far"].items()) + " |" for m, r in reports.items()]
        out += ["", "Every model at its second level, where 5 % of the held-back official lists alarm:", "",
                "| Model | level | mean latency tune | tune_sparse | mixed | false alarms % mixed |", "|---|---|---|---|---|---|"]
        out += [f"| {m} | {r['tau_official']:.4f} | {r['strict']['tune']:.1f} | {r['strict']['tune_sparse']:.1f} | "
                f"{r['strict']['mixed']:.1f} | " + ", ".join(
                    f"{k} {100 * r['strict_tables']['mixed'][k]['far']:.1f}" for k in RECORDERS
                    if r["strict_tables"]["mixed"][k]["far"] is not None) + " |" for m, r in reports.items()]
        for m, r in reports.items():
            t = r["cost_tables"]
            out += ["", f"### {m} at its common level, choosing lists", *HEAD]
            out += [_row(k, t[k]) for name in OFFICIAL_TUNE for k in (name, f"{name}, double tips")]
            out += [_row(f"mixed: {k}", v) for k, v in t["mixed"].items()]
    if final:
        out += ["", "## Official val (offline path), once", "", "| Case | number | " + " | ".join(final["models"]) +
                " | range of the six refits (n1) |", "|---|---|" + "---|" * (len(final["models"]) + 1)]
        for c in n1.CASES:
            out.append(f"| {c} | level | " + " | ".join(f"{m['taus'][c]:.4f}" for m in final["models"].values()) + " | - |")
            for key, form in (("far", ".2f"), ("missed", ".0f"), ("premature", ".0f"), ("lat_med", ".1f"), ("lat_mean", ".1f"),
                              ("f1", ".3f")):
                span = final["refit_range"].get(c, {}).get(key)
                out.append(f"| {c} | {key} | " + " | ".join(f"{m['val'][c][key]:{form}}" for m in final["models"].values())
                           + (f" | {span[0]:{form}} to {span[1]:{form}} |" if span else " | - |"))
        if "v1_equals_n1" in final:
            out += ["", f"model_v1's val numbers equal those stored by n1: {final['v1_equals_n1']}."]
        for c, text in (("pooled", "common level"), ("case1", "case 1 level"), ("case2", "case 2 level")):
            for m, r in final["models"].items():
                out += ["", f"### Final mixed list, {m} at its {text} ({r['taus'][c]:.4f})", *HEAD]
                out += [_row(k, v) for k, v in r["mixed"][c].items()]
    out += ["", "## Deviations from the plan and choices it left open", "",
            f"- Recorder shares in the training list {TRAIN_SHARE} (order {RECORDERS}), because the present training set already "
            "holds 11250 official scans; equal shares in all other lists.",
            "- Pooling of the level scans: official lists and mixed list one half each. The 5 % condition is applied to `tune` and "
            "`tune_sparse` separately.",
            f"- {RULE_NOTE}",
            "- The smoothing is the stored model's; it was not chosen anew.",
            "- Loop recorders: noise strength 0.25 to 4 times track B's, line rate 0.7 to 8 Hz, gains fixed at track B's.",
            "- Double-tip weight: all rows of double-tip scans, detection and class trees. With flat prior weights both are multiplied.",
            "- Candidate C: only the detection trees are more, so its class trees equal A's.",
            f"- Detection rows: every 6th line of the present set; mixed scans thinned to at most {ROW_LIMIT} rows in all (see d2.log)."]
    if lists and not lists["complete"]:
        out.append("- Stage 1 stopped before all planned scans were built (see the table of scans).")
    if choice and choice["missing"]:
        out.append(f"- Not fitted, so not compared: {', '.join(choice['missing'])} (see d2.log).")
    (OUT / "summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    log(f"wrote {OUT / 'summary.md'}")


# ---------------------------------------------------------------- stage 6: verdict

def publish(source: Path) -> dict:
    """Copy the winner to MODEL_V2 unless another file is there already; path, sha256, size and any refusal."""
    data = source.read_bytes()
    info = {"path": None, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "refused": None}
    if not MODEL_V2.exists():
        partial = OUT / (MODEL_V2.name + ".partial")
        partial.write_bytes(data)
        try:
            os.rename(partial, MODEL_V2)  # on Windows this fails, not overwrites, if the target has appeared
        except FileExistsError:
            pass
    if MODEL_V2.read_bytes() == data:
        info["path"] = (MODEL_V2.relative_to(REPO) if MODEL_V2.is_relative_to(REPO) else MODEL_V2).as_posix()
    else:
        info["refused"] = f"{MODEL_V2.name} exists with other content and was not overwritten"
    return info


def write_verdict(number: int) -> dict:
    """verdict<number>.json and .md from choice.json and final.json; kept if it exists."""
    path = OUT / f"verdict{number}.json"
    if path.exists():
        log(f"verdict: {path.name} exists, skipped")
        return json.loads(path.read_text(encoding="utf-8"))
    read = lambda n: json.loads((OUT / n).read_text(encoding="utf-8"))
    lists, choice, final = read("lists.json"), read("choice.json"), read("final.json")
    chosen, models = choice["chosen"], list(final["models"])
    kept = chosen == REFERENCE
    title = lambda m: "model_v1" if m == "v1" else f"model {m}"
    head = (f"**Keep {'the stored one (model_v1)' if chosen == 'v1' else title(chosen)}**" if kept else f"**Winner {title(chosen)}**")
    spec = None if kept else CANDIDATES[chosen]
    source = MODELS.get(chosen, OUT / f"model_{chosen}.npz")
    pooled_up = lambda x: math.ceil(x * 1e5 - 1e-9) / 1e5  # rounded up: the 5 % rule still holds
    verdict = {"winner": None if kept else chosen, "model": chosen, "reference": REFERENCE, "spec": spec,
               "file": str(source), "written": time.strftime("%Y-%m-%d %H:%M"),
               "repo_model": publish(source) if number == 1 and not kept else None,
               "commit": "", "commit_note": "empty: the chain does not commit; the session that commits the model fills it in",
               "levels_to_use": {"track B's loop (common level: official and mixed clean scans, one half each)": pooled_up(final["models"][chosen]["taus"]["pooled"]),
                                 "official scans, case 1": final["models"][chosen]["taus"]["case1"],
                                 "official scans, case 2": final["models"][chosen]["taus"]["case2"]},
               "rule_note": RULE_NOTE, "qualifying": choice["qualifying"], "qualifying_common": choice["qualifying_common"],
               "qualifying_strict": choice["qualifying_strict"],
               "not_compared": choice["missing"], "val_check": final["verdict"], "refit_range": final["refit_range"],
               "levels": {m: r["taus"] for m, r in final["models"].items()}, "val": {m: r["val"] for m, r in final["models"].items()},
               "mixed_final": {m: r["mixed"] for m, r in final["models"].items()},
               "choosing_cost": {m: r["cost"] for m, r in choice["reports"].items()}, "lists": lists, "smoke": OLD_LIMIT is not None}
    where = f"../HackathonNSF_ext/copilot_data/{OUT.relative_to(build.DATA).as_posix()}"
    text = [f"{head} (retraining {number} of the night job, {verdict['written']}, PC Tim; `results/track_a/"
            f"{'d2_mixed.py' if number == 1 else 'd4_second.py'}`, tables `{where}/summary.md`, numbers `{where}/{path.name}`)."]
    if verdict["smoke"]:
        text[0] = "SMOKE TEST, the numbers mean nothing. " + text[0]
    if kept and number == 1:
        text.append("Keep the stored one, track B needs no repeat.")
    if not kept:
        repo, use = verdict["repo_model"], verdict["levels_to_use"]
        if repo:
            text.append((f"Model file `{repo['path']}`" if repo["path"] else f"NOT COPIED: {repo['refused']}; model file `{source.as_posix()}`")
                        + f", sha256 `{repo['sha256']}`, {repo['bytes']} bytes, commit: not yet.")
        text.append("Alarm levels to use: " + "; ".join(f"{k}: **{v:g}**" for k, v in use.items()) + ".")
    if spec:
        text.append(f"Settings: double-tip weight {spec['double']:g}, {spec['trees']} detection trees, features {spec['features']}.")
    text.append(f"Mean latency cost on `tune` / `tune_sparse` / mixed choosing list, each model at its own common level (5 % "
                "false alarms, official and mixed clean scans one half each): "
                + "; ".join(f"{title(m)} {c['tune']:.1f} / {c['tune_sparse']:.1f} / {c['mixed']:.1f}"
                            for m, c in verdict["choosing_cost"].items())
                + f". Qualifying at both levels: {', '.join(choice['qualifying']) or 'none'} (common level: "
                f"{', '.join(choice['qualifying_common']) or 'none'}; level from official clean scans: "
                f"{', '.join(choice['qualifying_strict']) or 'none'}). {RULE_NOTE}")
    if choice["missing"]:
        text.append(f"Not compared, because not fitted: {', '.join(choice['missing'])}.")
    if not lists["complete"]:
        text.append(f"Fewer scans than planned: {lists['scans']}.")
    text.append("Official val as a check, offline path: " + ", ".join(
        f"{c.replace('case', 'case ')} {v}" for c, v in final["verdict"].items())
        + " (\"worse\" = missed or mean latency above the range of the six refits of n1).")
    rows = [["Number", *map(title, models)], ["---"] * (len(models) + 1)]
    for c, name in (("pooled", "common level"), ("case1", "case 1"), ("case2", "case 2")):
        get = lambda f: [f(final["models"][m]) for m in models]
        rows.append([f"{name}: level", *get(lambda r: f"{pooled_up(r['taus'][c]):g}")])
        if c != "pooled":
            rows += [
                 [f"{name}: val FAR; missed / premature of 40", *get(lambda r: f"{r['val'][c]['far']:.2f}; {r['val'][c]['missed']} / {r['val'][c]['premature']}")],
                 [f"{name}: val latency median / mean; macro-F1", *get(lambda r: f"{r['val'][c]['lat_med']:.1f} / {r['val'][c]['lat_mean']:.1f}; {r['val'][c]['f1']:.3f}")]]
        far = lambda r, k: "-" if r["mixed"][c][k]["far"] is None else f"{100 * r['mixed'][c][k]['far']:.1f}"
        rows += [[f"{name}: mixed final list, false alarms % ({', '.join(RECORDERS)})", *get(lambda r: " / ".join(far(r, k) for k in RECORDERS))],
                 [f"{name}: mixed final list, missed of damaged; of double tips", *get(lambda r: "; ".join(
                     f"{r['mixed'][c][k]['missed']} of {r['mixed'][c][k]['damaged']}" for k in ("all", "all, double tips")))]]
    out = [line for t in text for line in textwrap.wrap(t, 114, break_long_words=False, break_on_hyphens=False)]
    out += ["", *("| " + " | ".join(r) + " |" for r in rows)]
    (OUT / f"verdict{number}.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    write_json(path, verdict)
    log(f"verdict {number}: {text[0]}")
    return verdict


def insert_once(page: Path, paragraph: str) -> str:
    """Put the paragraph, indented like the marker, after the marker's line; "done" or why not. Line endings are kept."""
    before = page.read_bytes()
    lines = before.decode("utf-8").splitlines(keepends=True)
    at = [i for i, line in enumerate(lines) if MARKER in line]
    if len(at) != 1:
        return f"marker found {len(at)} times in {page}"
    line = lines[at[0]]
    body = line.rstrip("\r\n")
    eol = line[len(body):] or "\n"
    indent = body[:len(body) - len(body.lstrip())]
    new = [(indent + t if t else "") + eol for t in paragraph.rstrip("\n").split("\n")]
    if lines[at[0] + 1:at[0] + 1 + len(new)] == new:
        return "done"
    lines[at[0]] = body + eol
    lines[at[0] + 1:at[0] + 1] = new
    partial = OUT / (page.name + ".partial")  # same drive as the page, outside the repo
    partial.write_bytes("".join(lines).encode("utf-8"))
    if page.read_bytes() != before:
        return "the page changed meanwhile"
    os.replace(partial, page)
    return "done"


def insert_verdict() -> bool:
    """Insert verdict1.md into PAGE, once (verdict1.json remembers it). False: the second retraining must not start."""
    path = OUT / "verdict1.json"
    verdict = json.loads(path.read_text(encoding="utf-8"))
    if "inserted" in verdict:
        log("verdict 1: already inserted, skipped")
        return True
    for attempt in range(5):  # an editor or git may hold the page for a moment
        try:
            result = insert_once(PAGE, (OUT / "verdict1.md").read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as exc:
            result = f"{type(exc).__name__}: {exc}"
        if result == "done":
            write_json(path, verdict | {"inserted": f"{time.strftime('%Y-%m-%d %H:%M')} {PAGE}"})
            log(f"verdict 1: inserted into {PAGE}")
            return True
        log(f"verdict 1: not inserted ({result}), attempt {attempt + 1} of 5")
        time.sleep(60 if OLD_LIMIT is None else 1)
    return False


# ---------------------------------------------------------------- running unattended

def lock():
    """Hold OUT/lock for the life of this process; None if another run has it."""
    import msvcrt
    stream = open(OUT / "lock", "a")
    try:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return None
    return stream


def watchdog(hours: float) -> threading.Timer:
    """Kill this run and its own child processes after `hours`: the budget checks cannot see a hanging worker."""
    def stop() -> None:
        log(f"hard limit of {hours:.2f} h reached: killed")
        for child in psutil.Process().children(recursive=True):
            try:
                child.kill()
            except psutil.Error:
                pass
        os._exit(2)
    timer = threading.Timer(3600 * hours, stop)
    timer.daemon = True
    timer.start()
    return timer


def job_text() -> str:
    """Whether this process sits in a Windows job that kills it when the session that started it ends."""
    import ctypes
    kernel, inside, info = ctypes.windll.kernel32, ctypes.c_int(0), (ctypes.c_ubyte * 144)()
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.IsProcessInJob(ctypes.c_void_p(kernel.GetCurrentProcess()), None, ctypes.byref(inside))
    if not inside.value:
        return "in no job"
    if not kernel.QueryInformationJobObject(None, 9, info, 144, None):  # 9: extended limits; flags at byte 16
        return "in a job, limits unknown"
    return f"in a job, killed with it: {bool(int.from_bytes(bytes(info[16:20]), 'little') & 0x2000)}"


def detach(argv: list[str]) -> int:
    """Start this script again as a hidden process outside the caller's console and job."""
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    command = [sys.executable, "-u", str(Path(__file__).resolve()), *argv]
    with open(OUT / "out.log", "ab") as stream:
        kw = dict(stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, cwd=REPO, close_fds=True)
        try:
            child = subprocess.Popen(command, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kw)
        except OSError as exc:
            print(f"cannot leave the caller's job ({exc}); it may end with the session")
            child = subprocess.Popen(command, creationflags=flags, **kw)
    time.sleep(8)
    print(f"process {child.pid} {'runs' if child.poll() is None else f'ended with code {child.returncode}'}; log {OUT / 'd2.log'}")
    return 0


def run_second(hours: float, workers: int) -> int:
    """Stage 7: the second retraining in a process of its own, so its code is read only now."""
    smoke = ["--smoke"] if OLD_LIMIT is not None else []
    command = [sys.executable, "-u", str(SECOND)]
    try:
        ready = SECOND.exists() and subprocess.run([*command, "--check", *smoke], cwd=REPO, timeout=1800).returncode == 0
    except subprocess.TimeoutExpired:
        ready = False
    if not ready:
        log(f"stage 7: second stage not available ({SECOND.name} is missing or fails its check)")
        return 0
    log(f"stage 7: {SECOND.name}, {hours} h")
    code = subprocess.run([*command, "--hours", str(hours), "--workers", str(workers), *smoke], cwd=REPO).returncode
    log(f"stage 7: ended with code {code}")
    return code


# ---------------------------------------------------------------- checks

def check_fit() -> None:
    """The fit step on the present training set alone gives model_v1 bit for bit."""
    t0 = time.time()
    rows = training_rows("v1", mixed=False)
    model = fit_candidate(rows, CANDIDATES["A"] | dict(double=1.0, flat=False, hide=[], trees=300))
    stored = te.load_model(MODELS["v1"])
    same = {part: all(np.array_equal(a, b) for a, b in zip(model[part], stored[part])) for part in ("det", "cls")}
    log(f"fit without mixed scans equals model_v1: {same}; {time.time() - t0:.0f} s, peak {n1.peak_gb():.1f} GB")
    assert all(same.values())


def check() -> None:
    """Recorders, truth, seeds, levels, statistics and the file format."""
    import tempfile

    from copilot.control.false_alarms import ConstantSpeed, record
    spans = {n: (v["base"], v["base"] + v["n"]) for n, v in datasets.LISTS.items() if n != "control_false_alarms"}
    ordered = sorted(spans.values())
    assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), "seed ranges overlap"
    assert all(hi <= lo2 or lo >= hi2 for n in BASES for lo, hi in [spans[n]] for lo2, hi2 in RESERVED)
    official = {e["labels"][k] for s in ("train", "val") for e in scoring.load_entries(s)
                for k in ("seed", "tip_seed", "surface_seed") if k in e["labels"]}
    assert not any(lo <= s < hi for s in official for lo, hi in spans.values()), "collision with an official seed"
    labs = {name: [make_label(name, i) for i in range(160)] for name in ("mix_train", "mix_choose", "mix_level")}
    combos = {(lab["degradation_class"], lab["pixel_size_nm"], lab["sample_category"]) for lab in labs["mix_choose"]}
    assert len(combos) == 5 * 2 * 10 and {lab["degradation_class"] for lab in labs["mix_level"]} == {0}
    print("seed ranges disjoint; 160 entries cover class x pixel size x kind; recorders in the first 160 of mix_train:",
          {r: sum(lab["recorder"] == r for lab in labs["mix_train"]) for r in RECORDERS}, flush=True)

    pick = {r: next(lab for lab in labs["mix_choose"] if lab["recorder"] == r and lab["degradation_class"] == 2) for r in RECORDERS}
    lab = pick["official"]
    name, i = "mix_choose", int(lab["scan_id"].split("_")[-1])
    plain = datasets.generate(datasets.label(name, i), fast=False)  # the organisers' own code path
    mine = record_scan(lab, datasets.generate(lab))
    assert np.array_equal(mine[0], plain["height_trace"]) and np.array_equal(mine[1], plain["height_retrace"])
    print(f"recorder official: {lab['scan_id']} equals datasets.generate, fast and original path", flush=True)

    lab = pick["loop"]
    scan, px, rate = datasets.generate(lab), float(lab["pixel_size_nm"]), lab["line_rate_hz"]
    ideal, noise, cut = scan["ideal"][:260], NoiseParams(**lab["loop_noise"]), 150
    assert np.array_equal(loop_record(ideal, px, lab["seed"], rate, NoiseParams()),
                          record(ideal, px, lab["seed"], ConstantSpeed(rate))[0]), "not track B's loop"
    later = ideal.copy()
    later[cut:] += np.random.default_rng(0).normal(size=later[cut:].shape)
    a, b, c = (loop_record(z, px, lab["seed"], rate, noise) for z in (ideal, later, ideal[:cut]))
    assert np.array_equal(a[:, :cut], b[:, :cut]) and np.array_equal(a[:, :cut], c) and not np.array_equal(a, b)
    print(f"recorder loop: equals false_alarms.record at track B's noise; lines before {cut} do not depend on later ones", flush=True)
    with_conf = np.stack(record_scan({**lab, "recorder": "loop_conf"}, scan))
    extra = with_conf - np.stack(record_scan(lab, scan))
    assert np.abs(extra - confounders_of(lab, scan)).max() < 1e-3 and extra.std() > 0.05
    feats = {}
    for r, lab in pick.items():
        F, vis, got, seconds = measure((name, int(lab["scan_id"].split("_")[-1])))
        assert got == json.loads(json.dumps(got)) == lab and not vis[:lab["onset_line"]].any() and vis.max() > 0
        assert np.array_equal(vis, build.measure_entry((name, int(lab["scan_id"].split("_")[-1])))[1])  # truth: contact image only
        feats[r] = (F, lab)
    assert not measure(("mix_level", 0))[1].any()
    print("visibility truth is zero before the onset and on a clean scan, and does not depend on the recorder", flush=True)

    rng = np.random.default_rng(1)
    u, v = rng.random(400), rng.random(100) ** 0.5
    tau = common_level(u, v)
    far = lambda t: 0.5 * (u >= t).mean() + 0.5 * (v >= t).mean()
    below = np.r_[u, v][np.r_[u, v] < tau].max()
    assert far(tau) <= 0.05 < far(below), "not the smallest level"
    _init(read_model("v1"))
    labels = [lab for _, lab in feats.values()] + [make_label("mix_level", 0)]
    F = [f for f, _ in feats.values()] + [measure(("mix_level", 0))[0]]
    s = {"labels": labels}
    s["p"], s["final"] = (np.stack(x) for x in zip(*(_score((f, float(lab["pixel_size_nm"]))) for f, lab in zip(F, labels))))
    want = train.run(np.stack(F), labels, te.load_model(MODELS["v1"]))
    assert np.array_equal(want[0], s["p"]) and np.array_equal(want[1], s["final"])
    for tau in (0.3, 0.886, 0.999):
        got, ref = stats(s, tau), n1.numbers(s, tau)
        assert (got["far"], got["missed"], got["premature"], got["median"], got["mean"]) == \
               (ref["far"], ref["missed"], ref["premature"], ref["lat_med"], ref["lat_mean"])
    print("level rule, scoring (train.run) and statistics (organisers' metrics) agree", flush=True)
    stored, te_model = te.load_model(MODELS["v1"]), te.MODEL
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.npz"
        write_model(path, stored, te.NAMES, CANDIDATES["A"])
        te.MODEL = path
        again = te.load_model()
        te.MODEL = te_model
    assert all(np.array_equal(x, y) for part in ("det", "cls") for x, y in zip(stored[part], again[part]))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        page = Path(tmp) / "page.md"
        for eol in (b"\r\n", b"\n"):
            old = eol.join(["# \u00e9".encode(), f"- x\u2028y".encode(), b"  " + MARKER.encode(), b"- next", b""])
            page.write_bytes(old)
            assert insert_once(page, "one\n\ntwo\n") == insert_once(page, "one\n\ntwo\n") == "done"
            assert page.read_bytes() == old.replace(MARKER.encode() + eol, MARKER.encode() + eol + b"  one" + eol + eol + b"  two" + eol)
        page.write_bytes(b"nothing here")
        assert insert_once(page, "x") != "done" and page.read_bytes() == b"nothing here"
    global MODEL_V2
    keep, MODEL_V2 = MODEL_V2, OUT / "check_v2.npz"
    try:
        MODEL_V2.unlink(missing_ok=True)
        assert publish(te.MODEL) == publish(te.MODEL) and publish(te.MODEL)["path"] and MODEL_V2.read_bytes() == te.MODEL.read_bytes()
        MODEL_V2.write_bytes(b"other")
        assert publish(te.MODEL)["refused"] and MODEL_V2.read_bytes() == b"other"
    finally:
        MODEL_V2.unlink(missing_ok=True)
        MODEL_V2 = keep
    cost = lambda a, b, mixed: {"cost": dict(tune=a, tune_sparse=a, mixed=mixed), "strict": dict(tune=b, tune_sparse=b, mixed=0)}
    fake = {"v1": cost(100, 100, 9), "A": cost(104, 106, 1), "B": cost(104, 104, 5), "C": cost(90, 90, 6), "D": cost(106, 90, 2)}
    assert select(fake, list("ABCD")) == ("B", {"both": ["B", "C"], "cost": ["A", "B", "C"], "strict": ["B", "C", "D"]})
    assert select(fake, ["A", "D"])[0] == "v1"
    print("model copy never overwrites other content; the rule needs both levels")
    print("page insertion: one place, line endings and other bytes kept, not repeated, refused without the marker")
    print("all checks passed")


def bench(n: int, workers: int) -> None:
    """Seconds per scan and recorder on the first entries of the smoke training list's seeds (nothing is stored)."""
    jobs = {r: [] for r in RECORDERS}
    for i in range(datasets.LISTS["mix_train"]["n"]):
        r = make_label("mix_train", i)["recorder"]
        if len(jobs[r]) < n:
            jobs[r].append(("mix_train", i))
        if all(len(j) == n for j in jobs.values()):
            break
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(measure, [("smoke_train", i) for i in range(2 * workers)]))  # warm-up: compile, load caches
        t0, flat = time.time(), [j for k in zip(*jobs.values()) for j in k]
        done = list(pool.map(measure, flat))
        wall = time.time() - t0
        peak = max((c.memory_info().peak_wset for c in psutil.Process().children()), default=0) / 2**30
    assert not any(isinstance(d, str) for d in done), done
    for r in RECORDERS:
        s = [d[3] for d in done if d[2]["recorder"] == r]
        print(f"{r:14} {np.mean(s):5.2f} s (min {min(s):.2f}, max {max(s):.2f}, n {len(s)})")
    total = sum(SIZES[name] for name in LISTS.values())
    print(f"{len(done)} scans in {wall:.0f} s with {workers} workers; worker peak {peak:.2f} GB; {total} planned scans "
          f"would take {total * wall / len(done) / 3600:.1f} h at this rate (equal shares)")


def run_stages(hours: float, workers: int) -> None:
    """Stages 1 to 5 within the budget; raises if there is nothing to conclude from."""
    start = time.time()
    if not stage_lists(workers, start + 3600 * (hours - (0.05 if OLD_LIMIT is not None else RESERVE_H))):
        raise RuntimeError("the lists are not ready; start the same command again")
    candidates = stage_fits(start + 3600 * hours)
    if not candidates:
        raise RuntimeError("no candidate model, nothing to compare")
    stage_final(stage_choice(candidates, workers), workers)
    summary()


def main() -> int:
    """Run the chain; 1 if something failed."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--second-hours", type=float, default=2.5)
    ap.add_argument("--workers", type=int, default=8)
    for flag in ("--detach", "--smoke", "--check", "--check-fit", "--summary"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--bench", type=int, metavar="N")
    args = ap.parse_args()
    if args.smoke:
        use_smoke()
    if args.bench:
        bench(args.bench, args.workers)
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    if args.detach:
        return detach([a for a in sys.argv[1:] if a != "--detach"])
    if args.check or args.check_fit or args.summary:
        (check if args.check else check_fit if args.check_fit else summary)()
        return 0
    held = lock()
    if held is None:
        log("another run is alive (d2/lock); this one ends")
        return 0
    start = time.time()
    log(f"job start: process {os.getpid()}, {job_text()}; budget {args.hours} + {args.second_hours} h, {args.workers} workers, "
        f"sizes {({n: datasets.LISTS[n]['n'] for n in LISTS.values()})}")
    timer = watchdog(args.hours + HARD_H)
    try:
        run_stages(args.hours, args.workers)
        write_verdict(1)
        inserted = insert_verdict()
    except Exception:
        log(f"job FAILED\n{traceback.format_exc()}")
        return 1
    finally:
        timer.cancel()
    if not inserted:
        log("the verdict is not on the track page, so the second retraining does not start")
        return 1
    code = run_second(args.second_hours, args.workers)
    log(f"job end after {(time.time() - start) / 3600:.2f} h")
    return int(code != 0)


if __name__ == "__main__":
    raise SystemExit(main())

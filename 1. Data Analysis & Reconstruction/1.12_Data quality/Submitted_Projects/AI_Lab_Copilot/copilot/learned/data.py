"""Track T, T1: training windows for the tip network, cut from scans regenerated from track A's seed lists.

    conda run -n microhack --no-capture-output python -m copilot.learned.data train 0 6000   # entries 0..5999
    conda run -n microhack --no-capture-output python -m copilot.learned.data tune           # whole list
    conda run -n microhack python -m copilot.learned.data                                    # self-check

A scan is regenerated from its list entry (`copilot.official.datasets`, bit-identical with the organisers'
simulator) and WINDOWS windows are cut from it. A window is the CONTEXT lines ending at line L (the newest line),
WIDTH columns from a random start, trace and retrace, each row minus its median, float16 nm. Half the windows of a
damaged scan end within 200 lines after the onset (where detection latency is decided), the rest anywhere from
line CONTEXT - 1 on. Choices are seeded by the scan seed, so a window is reproducible from its entry.

Per window the truth is: the tip of line L packed by `tipnet.pack_tip` (Auburn's z offset is a baseline shift, not
tip shape, and is dropped), `relief`, the peak-to-valley height of the true surface that line L's tip can touch
within the newest STRIPE lines (rows L - STRIPE + 1 - hy .. L + hy, columns widened by hx; hy, hx = kernel half
size), the class state of line L (0 before the onset), effective radius, L, onset, pixel size, list entry.

Output: shards of SHARD entries in <data>/learned/windows/<list>_<first>.{x.npy,npz}; the .npz is written last,
so a shard counts as finished when it exists and an interrupted run resumes. <data> is env COPILOT_DATA, else
../HackathonNSF_ext/copilot_data next to the repo (outside git; everything in it can be regenerated).
Track A's lists keep away from the official validation seeds and from afMLevel data (their self-check).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from copilot.contracts import TipParams
from copilot.official import datasets

CONTEXT, WIDTH, STRIPE = 128, 512, 16          # same values as copilot.learned.tipnet (no torch import here)
KERNEL_HALF = (40, 72)
WINDOWS = 12
SHARD = 50
DATA = Path(os.environ.get("COPILOT_DATA", datasets.REPO.parent / "HackathonNSF_ext" / "copilot_data"))
OUT = DATA / "learned" / "windows"
META_KEYS = ("tip", "relief", "cls", "radius", "line", "onset", "pixel", "entry")


def _pack(tip: TipParams) -> np.ndarray:
    from copilot.learned.tipnet import pack_tip          # lazy: workers that only cut windows skip torch
    return pack_tip(tip)


def choose_windows(lab: dict, n: int = WINDOWS) -> list[tuple[int, int]]:
    """(newest line L, first column) of the n windows of a scan, seeded by the scan seed."""
    rng = np.random.default_rng([lab["seed"], 7])
    lo, hi = CONTEXT - 1, datasets.N - 1
    onset = lab["onset_line"]
    out = []
    for k in range(n):
        if lab["degradation_class"] and k % 2 == 0:
            a = max(onset, lo)
            line = int(rng.integers(a, min(a + 200, hi) + 1))
        else:
            line = int(rng.integers(lo, hi + 1))
        out.append((line, int(rng.integers(0, datasets.N - WIDTH + 1))))
    return out


def prepare(trace: np.ndarray, retrace: np.ndarray, line: int, c0: int) -> np.ndarray:
    """The network input for newest line `line` and first column `c0` from raw height images (rows = lines,
    nm): (2, CONTEXT, WIDTH) float16, each row minus its median. Training windows and inference both use this."""
    if line < CONTEXT - 1:
        raise ValueError(f"needs {CONTEXT} lines of context: line >= {CONTEXT - 1}")
    out = np.empty((2, CONTEXT, WIDTH), np.float16)
    for ch, img in enumerate((trace, retrace)):
        win = np.asarray(img)[line - CONTEXT + 1: line + 1, c0: c0 + WIDTH].astype(np.float64)
        if win.shape != (CONTEXT, WIDTH):
            raise ValueError(f"window out of range: line {line}, columns {c0}..{c0 + WIDTH - 1}")
        out[ch] = win - np.median(win, axis=1, keepdims=True)
    return out


def cut_entry(job: tuple[str, int]) -> tuple[np.ndarray, dict]:
    """Windows (WINDOWS, 2, CONTEXT, WIDTH) float16 and their truth for one list entry."""
    name, i = job
    lab = datasets.label(name, i)
    scan = datasets.generate(lab)
    _, tips, _ = datasets._sim()
    px = lab["pixel_size_nm"]
    kind = tips.CLASSES[lab["degradation_class"]]
    schedule = tips.tip_schedule(kind, lab["onset_line"], **({} if kind == "clean" else lab["tip_params"]))
    hy, hx = (math.ceil(h / px) for h in KERNEL_HALF)   # kernel reach in nm (1 nm/px grid) -> rows/cols here
    surface = scan["true_surface"]
    x = np.empty((WINDOWS, 2, CONTEXT, WIDTH), np.float16)
    meta = {k: [] for k in META_KEYS}
    for w, (line, c0) in enumerate(choose_windows(lab)):
        x[w] = prepare(scan["height_trace"], scan["height_retrace"], line, c0)
        rows = slice(max(0, line - STRIPE + 1 - hy), min(datasets.N, line + hy + 1))
        cols = slice(max(0, c0 - hx), min(datasets.N, c0 + WIDTH + hx))
        tip = TipParams.from_auburn(schedule[line])
        meta["tip"].append(_pack(tip))
        meta["relief"].append(float(np.ptp(surface[rows, cols])))
        meta["cls"].append(lab["degradation_class"] if lab["degradation_class"] and line >= lab["onset_line"] else 0)
        meta["radius"].append(tip.effective_radius_nm)
        meta["line"].append(line)
        meta["onset"].append(lab["onset_line"])
        meta["pixel"].append(px)
        meta["entry"].append(i)
    return x, meta


def build(name: str, start: int = 0, stop: int | None = None, *, workers: int = 12,
          out: Path | None = None) -> Path:
    """Cut windows from entries start..stop-1 of a list (whole shards); return the output folder."""
    out = Path(out or OUT)
    out.mkdir(parents=True, exist_ok=True)
    n = datasets.LISTS[name]["n"]
    stop = n if stop is None else min(stop, n)
    os.environ.setdefault("NUMBA_NUM_THREADS", "2")  # inherited by the workers: no oversubscription
    with ProcessPoolExecutor(workers) as pool:
        for first in range(start - start % SHARD, stop, SHARD):
            target = out / f"{name}_{first:05d}.npz"
            if target.is_file():
                continue
            t0 = time.perf_counter()
            last = min(first + SHARD, n)
            done = list(pool.map(cut_entry, [(name, i) for i in range(first, last)]))
            xfile = out / f"{name}_{first:05d}.x.npy"
            with open(xfile.with_name(xfile.name + ".partial"), "wb") as f:
                np.save(f, np.concatenate([d[0] for d in done]))
            os.replace(xfile.with_name(xfile.name + ".partial"), xfile)
            meta = {k: np.asarray([v for d in done for v in d[1][k]]) for k in META_KEYS}
            with open(target.with_name(target.name + ".partial"), "wb") as f:
                np.savez(f, list=name, **meta)
            os.replace(target.with_name(target.name + ".partial"), target)
            print(f"{target.name}: {last - first} scans, {len(meta['line'])} windows in "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
    return out


def shards(names, folder=None, union=False) -> list[Path]:
    """Finished shards (.npz paths) of the given lists, in list and entry order.

    folder: one folder, or several (a list, or a string with commas); for each list the shards come from the
    LAST given folder that has any of that list, so "windows,windows_v2" takes rebuilt lists from windows_v2.
    union=True takes every folder's shards of each list instead (e.g. both versions of the sparse scenes)."""
    if folder is None:
        folders = [OUT]
    elif isinstance(folder, (str, Path)):
        folders = [Path(f) for f in str(folder).split(",")]
    else:
        folders = [Path(f) for f in folder]
    found = []
    for name in names:
        for f in (folders if union else reversed(folders)):
            hits = sorted(f.glob(f"{name}_[0-9]*.npz"))      # digits: "train_*" would take train_sparse too
            if hits:
                found += hits
                if not union:
                    break
    return found


def load_meta(paths) -> dict[str, np.ndarray]:
    """Truth of all windows in the shards, concatenated, plus `shard` and `row` (index inside the shard)."""
    parts = {k: [] for k in (*META_KEYS, "shard", "row")}
    for s, p in enumerate(paths):
        with np.load(p) as a:
            for k in META_KEYS:
                parts[k].append(a[k])
            parts["shard"].append(np.full(len(a["line"]), s))
            parts["row"].append(np.arange(len(a["line"])))
    return {k: np.concatenate(v) for k, v in parts.items()}


def open_windows(npz: Path) -> np.ndarray:
    """The window array of a shard, memory-mapped (float16, (n, 2, CONTEXT, WIDTH))."""
    return np.load(npz.with_name(npz.name.replace(".npz", ".x.npy")), mmap_mode="r")


def _self_check() -> None:
    import tempfile
    from copilot.learned.tipnet import unpack_tip
    global SHARD
    with tempfile.TemporaryDirectory() as tmp:
        SHARD = 5  # workers see the default (50) but only the parent uses SHARD
        t0 = time.perf_counter()
        build("tune", 0, 10, workers=5, out=Path(tmp))
        dt = time.perf_counter() - t0
        paths = shards(["tune"], tmp)
        assert [p.name for p in paths] == ["tune_00000.npz", "tune_00005.npz"]
        m = load_meta(paths)
        x = np.concatenate([open_windows(p) for p in paths])
        assert x.shape == (10 * WINDOWS, 2, CONTEXT, WIDTH) and x.dtype == np.float16 and np.isfinite(x).all()
        assert np.abs(np.median(x[:, :, :, :].astype(np.float32), axis=3)).max() < 0.05, "row medians not removed"
        assert (m["line"] >= CONTEXT - 1).all() and (m["line"] < datasets.N).all()
        assert (m["relief"] >= 0).all()   # 0: flat ground only, nothing to see (loss is zero there)
        # truth: the packed tip of line L is Auburn's tip state of that line; classes switch on at the onset
        _, tips, _ = datasets._sim()
        for j in (3, 15, 40, 47, 99):
            lab = datasets.label("tune", int(m["entry"][j]))
            kind = tips.CLASSES[lab["degradation_class"]]
            sched = tips.tip_schedule(kind, lab["onset_line"], **({} if kind == "clean" else lab["tip_params"]))
            assert unpack_tip(m["tip"][j]) == TipParams.from_auburn(sched[int(m["line"][j])])
            want_cls = lab["degradation_class"] if m["line"][j] >= lab["onset_line"] >= 0 else 0
            assert m["cls"][j] == want_cls
        damaged = m["onset"] >= 0
        near = damaged & (m["line"] >= m["onset"]) & (m["line"] <= m["onset"] + 200)
        assert near.sum() >= damaged.sum() // 2, "half the windows of damaged scans must follow the onset"
        # reproducible: the same entry gives the same windows
        again, meta = cut_entry(("tune", 7))
        k = int(np.flatnonzero(m["entry"] == 7)[0])
        assert np.array_equal(again, x[k: k + WINDOWS]) and np.array_equal(meta["tip"], m["tip"][k: k + WINDOWS])
        assert build("tune", 0, 10, workers=1, out=Path(tmp)) == Path(tmp)   # resume: nothing to do
        cls_seen = sorted(set(m["cls"].tolist()))
        print(f"ok   10 scans -> {len(x)} windows in {dt:.0f} s (5 workers), classes seen {cls_seen}, "
              f"relief {m['relief'].min():.1f}..{m['relief'].max():.1f} nm ({(m['relief'] < 1).mean():.0%} below 1 nm), "
              f"radius {m['radius'].min():.1f}..{m['radius'].max():.1f} nm")
        del x
    print("all checks passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        build(sys.argv[1], *(int(a) for a in sys.argv[2:4]))
    else:
        _self_check()

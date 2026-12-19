"""B1: which detector should `TipTracker` use after an event? Test set, variants a-d, second model, final numbers.

Run from the repo root, in this order (each step caches into ../HackathonNSF_ext/copilot_data/b1_*):
    $env:PYTHONPATH='.'; $env:NUMBA_NUM_THREADS='1'     (bash: PYTHONPATH=. NUMBA_NUM_THREADS=1 ...)
    F:/Anaconda/envs/microhack/python.exe results/track_a/b1_rearm.py build     # test set measurements
    ... b1_rearm.py cause     # same scenes, constant tip of 2 / 8 / 12 / 20 / 30 nm from line 0, one fresh detector
    ... b1_rearm.py train     # measurements of segments that start at an already changed tip (train seeds)
    ... b1_rearm.py fit       # second model, written to b1_model.npz
    ... b1_rearm.py choose    # alarm levels on the choosing half
    ... b1_rearm.py final     # all variants at their chosen levels on the final half (exact re-measurement)
    ... b1_rearm.py extra     # same levels on single changes of every damage class and on sparse scenes
    ... b1_rearm.py tracker   # the built `TipTracker` on the final half, must equal variant c

Test set: the 600 `tune` entries (scene, noise, confounder seeds no fit uses), 50 per scene kind x pixel size:
A (20 per cell) two changes, B (20) one change, C (10) none. Abrupt radius steps; change lines and radii drawn from a
generator seeded by the entry. Half of each group of each cell chooses settings, the other half is for the final table.
"""
from __future__ import annotations

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from copilot.detect import tip_event as te
from copilot.features.build import DATA
from copilot.features.lines import measure_scan
from copilot.official import datasets

WORKERS = 6
N = datasets.N
TEST, CAUSE, TRAIN, MODEL, LEVELS = (DATA / f"b1_{n}" for n in (
    "test.pkl", "cause.pkl", "train.npz", "model.npz", "levels.json"))  # pickles written here only
VIS_NM = 0.3
WAIT = te.FIRST_LINE
N_TRAIN = {"train": 2400, "train_sparse": 800}
RADII = (2.0, 8.0, 12.0, 20.0, 30.0)
BASE = (20, WAIT)          # local lines of a segment's own baseline (variant c)
FALSE_TARGET = 0.05        # chosen levels: at most this share of B-type re-armed segments raises an event


# ------------------------------------------------------------------------------------------------------ scans
def simulate(lab: dict, schedule: list, refs: tuple = ()) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Trace, retrace of the label's scene and noise under `schedule`, and per reference schedule the largest
    contact-image difference per line (nm)."""
    from copilot.official.sparse import sparse_surface
    surfaces, _, twin = datasets._sim(True)
    px = lab["pixel_size_nm"]
    make = sparse_surface if lab["sample_source"] == "sparse" else surfaces.generate_surface
    surface = make(lab["sample_category"], seed=lab["surface_seed"], pixel_size_nm=px)
    s = twin.simulate_scan(surface, schedule, px, seed=lab["seed"], line_rate_hz=lab["line_rate_hz"],
                           confounders=twin.Confounders(**lab["confounders"]))
    off = np.array([t.z_offset_nm for t in schedule])[:, None]
    vis = [np.abs(s["ideal"].astype(np.float64) - off - twin.dilate_rows(surface, ref, px)).max(axis=1)
           for ref in refs]
    return s["height_trace"], s["height_retrace"], vis


def design(i: int) -> dict:
    """Group, half, change lines and radii of test entry i (entries i//5 share scene kind and pixel size)."""
    lab = datasets.label("tune", i)
    cell = (i // 10) % 6, (i // 5) % 2
    k = (i // 60) * 5 + i % 5                       # 0..49 within the cell
    group = "A" if k % 5 < 2 else "B" if k % 5 < 4 else "C"
    half = "choose" if (k // 5) % 2 == 0 else "final"
    rng = np.random.default_rng([20261215, i])
    changes, radii = [], []
    if group == "A":
        c1 = int(rng.integers(110, 601))
        c2 = int(rng.integers(c1 + 150, min(c1 + 500, 901)))
        r1 = float(rng.uniform(5, 20))
        changes, radii = [c1, c2], [r1, float(rng.uniform(r1 + 5, 40))]
    elif group == "B":
        changes, radii = [int(rng.integers(110, 601))], [float(rng.uniform(5, 35))]
    return {"i": i, "cell": cell, "group": group, "half": half, "changes": changes, "radii": radii,
            "px": lab["pixel_size_nm"], "kind": lab["sample_category"]}


def schedules(d: dict) -> tuple[list, tuple]:
    from simulator.tips import TipState
    sched = [TipState()] * N
    refs = []
    for c, r in zip(d["changes"], d["radii"]):
        refs.append(sched)
        sched = sched[:c] + [TipState(radius_nm=r)] * (N - c)
    return sched, tuple(refs)


def test_scan(i: int):
    d = design(i)
    datasets._sim(True)
    sched, refs = schedules(d)
    return (d, *simulate(datasets.label("tune", i), sched, refs))


def logits(F: np.ndarray, px: float, trees: tuple) -> np.ndarray:
    return te.predict(te.temporal_scan(F.astype(np.float32), px), trees)[:, 0]


def smoothed(raw: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate(([0.0], np.cumsum(raw)))
    y = np.arange(raw.size)
    lo = np.maximum(0, y + 1 - n)
    return (c[y + 1] - c[lo]) / (y + 1 - lo)


def first_at(score: np.ndarray, level: float) -> int:
    """First local line >= WAIT whose score reaches level, -1 if none."""
    hit = np.flatnonzero(score[WAIT:] >= level)
    return WAIT + int(hit[0]) if hit.size else -1


TAU_LOGIT = float(np.log(te.TAU / (1 - te.TAU)))


def job_test(i: int) -> dict:
    d, T, R, vis = test_scan(i)
    m = te.load_model()
    F0 = measure_scan(T, R, d["px"]).astype(np.float32)
    first = first_at(smoothed(logits(F0, d["px"], m["det"]), m["smooth"]), TAU_LOGIT)
    F1 = measure_scan(T[first:], R[first:], d["px"]).astype(np.float32) if first >= 0 else None
    return {**d, "vis": [float(v.max()) for v in vis],
            "vis_line": [int(np.argmax(v > VIS_NM)) if (v > VIS_NM).any() else -1 for v in vis],
            "first": first, "F1": F1}


def pool_map(fn, jobs: list, chunk: int = 4) -> list:
    t0, out = time.perf_counter(), []
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, r in enumerate(ex.map(fn, jobs, chunksize=chunk)):
            out.append(r)
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(jobs)} after {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"{fn.__name__}: {len(jobs)} jobs in {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def build() -> None:
    TEST.write_bytes(pickle.dumps(pool_map(job_test, list(range(600)))))


# ------------------------------------------------------------------------------------------------------ cause
ABS = [k for k, n in enumerate(te.NAMES) if n.endswith(":e32") or n in (
    "log_relief", "n_tops", "n_tops_e32", "up_e32", "down_e32")]


def job_cause(i: int) -> dict:
    """Constant tip from line 0 on one scene: final smoothed-logit maximum per radius, and swaps of the absolute
    level features (ABS) between the blunt and the sharp run of the same scene."""
    datasets._sim(True)
    from simulator.tips import TipState
    lab = datasets.label("tune", i)
    m, px = te.load_model(), lab["pixel_size_nm"]
    X = {}
    for r in RADII:
        T, R, _ = simulate(lab, [TipState(radius_nm=r)] * N)
        X[r] = te.temporal_scan(measure_scan(T, R, px).astype(np.float32), px)

    def top(x: np.ndarray) -> float:
        return float(smoothed(te.predict(x, m["det"])[:, 0], m["smooth"])[WAIT:].max())

    out = {"i": i, "px": px, "kind": lab["sample_category"], "own": {r: top(X[r]) for r in RADII},
           "abs_from_sharp": {}, "rel_from_sharp": {}}
    rel = [k for k in range(len(te.NAMES)) if k not in ABS]
    for r in RADII[1:]:
        a, b = X[r].copy(), X[r].copy()
        a[:, ABS] = X[2.0][:, ABS]
        b[:, rel] = X[2.0][:, rel]
        out["abs_from_sharp"][r], out["rel_from_sharp"][r] = top(a), top(b)
    return out


def cause() -> None:
    jobs = [i for i in range(600) if i % 5 == 4 and (i // 60) < 6]   # 72 scenes, 6 per cell
    res = pool_map(job_cause, jobs, 2)
    CAUSE.write_bytes(pickle.dumps(res))
    for px in (1.0, 5.0):
        sel = [r for r in res if r["px"] == px]
        print(f"{px:g} nm/px, {len(sel)} scenes: scans with an alarm (p >= {te.TAU}) when the tip is constant")
        for key in ("own", "abs_from_sharp", "rel_from_sharp"):
            print(f"  {key:15s}", {r: sum(s[key][r] >= TAU_LOGIT for s in sel) for r in sel[0][key]})
    for kind in sorted({r["kind"] for r in res}):
        print(" ", kind, {(px, r): sum(s["own"][r] >= TAU_LOGIT for s in res if s["kind"] == kind and s["px"] == px)
                          for px in (1.0, 5.0) for r in RADII})


# ----------------------------------------------------------------------------------------------- second model
def job_train(job: tuple[str, int]):
    """One training segment: scan whose tip is already changed on line 0; a further change on 3 of 5 scans."""
    name, i = job
    datasets._sim(True)
    from simulator import tips
    lab = datasets.label(name, i)
    px = lab["pixel_size_nm"]
    rng = np.random.default_rng([77, lab["seed"]])
    # start state: 15 % sharp (a re-arm after a false alarm), 55 % blunt, else the damage of another class
    u = rng.random()
    if u < 0.15:
        start = tips.TipState()
    elif u < 0.70:
        start = tips.TipState(radius_nm=float(rng.uniform(4, 36)))
    else:
        kind = tips.CLASSES[int(rng.integers(2, 5))]
        start = tips.sample_tip_schedule(kind, seed=lab["seed"] + 50_000_000, pixel_size_nm=px)[0][-1]
    held = [start] * N
    if 0.15 <= u < 0.70 and rng.random() < 0.2:      # blunting ramp still running when the segment starts
        ramp, r0 = int(rng.integers(10, 200)), float(rng.uniform(2, start.radius_nm))
        for y in range(ramp):
            held[y] = replace(start, radius_nm=r0 + (start.radius_nm - r0) * y / ramp)
    onset, sched = -1, held
    if i % 5 < 3:
        onset = int(rng.integers(40, 922))
        v = rng.random()
        if v < 0.5 and start.radius_nm < 35:         # abrupt, blunter
            new = replace(start, radius_nm=float(rng.uniform(start.radius_nm + 3, 40)))
            sched = held[:onset] + [new] * (N - onset)
        else:
            kind = ("gradual_blunting", "double_tip", "debris_pickup")[int(rng.integers(3))]
            if kind == "gradual_blunting" and start.radius_nm >= 33:
                kind = "double_tip"
            if kind == "gradual_blunting":
                peak = float(rng.uniform(start.radius_nm + 3, 40))
                p = {"max_radius_nm": peak, "rate_nm_per_line": (peak - start.radius_nm) / int(rng.integers(32, 225))}
            else:
                p = tips.sample_tip_schedule(kind, seed=lab["seed"] + 60_000_000, pixel_size_nm=px)[1]["tip_params"]
            sched = held[:onset] + tips.tip_schedule(kind, onset, base=start, **p)[onset:]
    T, R, vis = simulate(lab, sched, (held,) if onset >= 0 else ())
    F = measure_scan(T, R, px).astype(np.float32)
    return F, (vis[0] if vis else np.zeros(N)).astype(np.float32), onset, px


def train_data() -> None:
    jobs = [(name, i) for name, n in N_TRAIN.items() for i in range(n)]
    res = pool_map(job_train, jobs, 8)
    np.savez_compressed(TRAIN, F=np.stack([r[0] for r in res]), vis=np.stack([r[1] for r in res]),
                        onset=np.array([r[2] for r in res]), px=np.array([r[3] for r in res]))


def fit() -> None:
    from copilot.detect.train import fit_trees
    with np.load(TRAIN) as a:
        F, vis, onset, px = a["F"], a["vis"], a["onset"], a["px"]
    t0, Xs, ys = time.perf_counter(), [], []
    for i in range(F.shape[0]):
        lines = np.arange(WAIT + i % 6, N, 6)
        seen = np.maximum.accumulate(vis[i]) > VIS_NM
        keep = lines if onset[i] < 0 else lines[(lines < onset[i]) | seen[lines]]
        Xs.append(te.temporal_scan(F[i], float(px[i]))[keep])
        ys.append(seen[keep])
    X, y = np.concatenate(Xs), np.concatenate(ys)
    trees = fit_trees(X, y, max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200,
                      l2_regularization=1.0)
    np.savez_compressed(MODEL, names="|".join(te.NAMES), smooth=4, **{f"det_{k}": a for k, a in zip(
        ("feat", "thr", "left", "right", "value", "roots", "base"), trees)})
    print(f"{F.shape[0]} scans ({(onset >= 0).sum()} with a further change), {X.shape[0]} rows "
          f"({y.mean():.2f} positive), {time.perf_counter() - t0:.0f} s")


def second_model() -> tuple:
    with np.load(MODEL) as a:
        return tuple(np.ascontiguousarray(a[f"det_{k}"]) for k in
                     ("feat", "thr", "left", "right", "value", "roots", "base"))


# -------------------------------------------------------------------------------------------------- variants
_trees2: tuple | None = None


def score(variant: str, F: np.ndarray, px: float) -> np.ndarray:
    """Alarm score per local line of a re-armed segment: smoothed logit, minus its own baseline for variant c."""
    global _trees2
    if variant.startswith("d") and _trees2 is None:
        _trees2 = second_model()
    m = te.load_model()
    s = smoothed(logits(F, px, _trees2 if variant.startswith("d") else m["det"]), m["smooth"])
    if variant.startswith("c") and s.size > WAIT:
        own = s[BASE[0]:BASE[1]]
        s = s - (own.max() if variant.startswith("cmax") else np.median(own))
    return s


def chain(d: dict, variant: str, level: float, measure, skip: int = 0) -> list[int]:
    """All event lines of one scan. `measure(start)` gives the measurements of a detector started there."""
    events = [d["first"]] if d["first"] >= 0 else []
    while events:
        start = events[-1] + skip
        if start + WAIT >= N:
            break
        k = first_at(score(variant, measure(start), d["px"]), level)
        if k < 0:
            break
        events.append(start + k)
    return events


def judge(d: dict, events: list[int]) -> dict:
    """Sort events into: correct first event per change (in [change, next change)), false ones."""
    ch = [*d["changes"], N]
    good = []
    for a, b in zip(ch[:-1], ch[1:]):
        own = [e for e in events if a <= e < b]
        good.append(own[0] if own else -1)
    ok = [g for g in good if g >= 0]
    false_first = int(bool(events) and events[0] not in ok)
    return {"good": good, "false": len(events) - len(ok), "false_first": false_first,
            "false_rearmed": len(events) - len(ok) - false_first,
            "exact": len(ok) == len(d["changes"]) and len(events) == len(ok)}


def table(rows: list[tuple[dict, list[int]]], title: str) -> dict:
    out = {"variant": title}
    for g in "ABC":
        sel = [(d, judge(d, e)) for d, e in rows if d["group"] == g]
        n = len(sel)
        if not n:
            continue
        ff, fr = (sum(j[k] for _, j in sel) for k in ("false_first", "false_rearmed"))
        out[g] = (f"{g} n {n}: false first {ff}, false re-armed {fr} in {sum(j['false_rearmed'] > 0 for _, j in sel)} "
                  f"scans ({fr / n:.2f}/scan), exact {sum(j['exact'] for _, j in sel)} ({np.mean([j['exact'] for _, j in sel]):.0%})")
        if g == "C":
            continue
        for k in range(1 if g == "B" else 2):
            lat = [j["good"][k] - d["changes"][k] for d, j in sel if j["good"][k] >= 0]
            out[g] += f"; change {k + 1} found {len(lat)} ({len(lat) / n:.0%}), latency med {np.median(lat):.0f} mean {np.mean(lat):.0f}"
        if g == "A":
            arm = [(d, j) for d, j in sel if j["good"][0] >= 0]
            f2 = sum(j["good"][1] >= 0 for _, j in arm)
            out[g] += f"; given first correct: second found {f2}/{len(arm)} ({f2 / len(arm):.0%}), exact {sum(j['exact'] for _, j in arm)}"
    print(title, *(f"   {out[g]}" for g in "ABC" if g in out), sep="\n", flush=True)
    return out


def approx(d: dict):
    """Measurements from the stored ones: exact for the second segment; for later ones the lines' own values are
    exact except the ghost features (their accumulators started at the first alarm) and the first row."""
    return lambda start: d["F1"][start - d["first"]:]


VARIANTS = ("b", "c", "cmax", "d")


def choose() -> None:
    res = [d for d in pickle.loads(TEST.read_bytes()) if d["half"] == "choose"]
    table([(d, chain(d, "a", TAU_LOGIT, approx(d))) for d in res], "a  present")
    levels = {"a": TAU_LOGIT}
    # constant segments: B scans whose first event is correct, full rest of the scan
    const = [d for d in res if d["group"] == "B" and d["changes"][0] <= d["first"] and d["first"] + WAIT < N]
    print(f"{len(const)} B-type re-armed segments choose the levels; target <= {FALSE_TARGET:.0%} with an event")
    for v in VARIANTS:
        if v == "d" and not MODEL.is_file():
            continue
        tops = np.sort([score(v, d["F1"], d["px"])[WAIT:].max() for d in const])[::-1]
        for share in (0.10, FALSE_TARGET, 0.02):
            level = float(tops[int(share * len(tops))]) + 1e-6
            table([(d, chain(d, v, level, approx(d))) for d in res], f"{v}  level {level:.3f} (<= {share:.0%})")
            if share == FALSE_TARGET:
                levels[v] = level
    LEVELS.write_text(json.dumps(levels, indent=1))


def extra_scan(i: int, what: str):
    """Scans outside the main test set. "mix_*": entry i of `tune` / `tune_sparse` with its own single change of any
    class (group B: one change, then constant or a blunting ramp that ends). "sparse_two": sparse scene of entry i
    with the abrupt change(s) of `design(i)`."""
    datasets._sim(True)
    from simulator import tips
    lab = datasets.label("tune" if what == "mix_tune" else "tune_sparse", i)
    if what == "sparse_two":
        d = design(i)
        sched, _ = schedules(d)
    else:
        d = {"i": i, "group": "B", "changes": [lab["onset_line"]], "radii": []}
        sched = tips.tip_schedule(tips.CLASSES[lab["degradation_class"]], lab["onset_line"], **lab["tip_params"])
    d.update(px=lab["pixel_size_nm"], kind=lab["sample_category"], cls=lab["degradation_class"], set=what)
    return (d, *simulate(lab, sched))


def job_final(job) -> tuple[dict, dict]:
    i, settings, *what = job
    d, T, R, _ = extra_scan(i, what[0]) if what else test_scan(i)
    cache: dict[int, np.ndarray] = {}

    def measure(start: int) -> np.ndarray:
        if start not in cache:
            cache[start] = measure_scan(T[start:], R[start:], d["px"])
        return cache[start]

    m = te.load_model()
    d["first"] = first_at(smoothed(logits(measure(0), d["px"], m["det"]), m["smooth"]), TAU_LOGIT)
    return d, {v: chain(d, v, level, measure) for v, level in settings.items()}


def final() -> None:
    levels = json.loads(LEVELS.read_text())
    jobs = [(i, levels) for i in range(600) if design(i)["half"] == "final"]
    res = pool_map(job_final, jobs)
    (DATA / "b1_final.pkl").write_bytes(pickle.dumps(res))
    for px in (None, 1.0, 5.0):
        print(f"\n==== final half, {'all' if px is None else f'{px:g} nm/px'}")
        for v, level in levels.items():
            table([(d, e[v]) for d, e in res if px in (None, d["px"])], f"{v}  level {level:.3f}")


def extra() -> None:
    """Chosen levels on other damage classes and on sparse scenes (nothing is chosen here)."""
    levels = json.loads(LEVELS.read_text())
    jobs = [(i, levels, "mix_tune") for i in range(600) if i % 5 and design(i)["half"] == "final"]
    jobs += [(i, levels, "mix_sparse") for i in range(300) if i % 5]
    jobs += [(i, levels, "sparse_two") for i in range(300)]
    res = pool_map(job_final, jobs)
    (DATA / "b1_extra.pkl").write_bytes(pickle.dumps(res))
    for what in ("mix_tune", "mix_sparse", "sparse_two"):
        for cls in ((None,) if what == "sparse_two" else (None, 1, 2, 3, 4)):
            print(f"\n==== {what}, class {cls or 'all'}")
            for v, level in levels.items():
                table([(d, e[v]) for d, e in res if d["set"] == what and cls in (None, d["cls"])],
                      f"{v}  level {level:.3f}")


def job_tracker(i: int) -> tuple:
    """The real `TipTracker` on one test scan: event lines, and whether its official answer equals the detector's."""
    from copilot import contracts as c
    from copilot.tracker.tracker import TipTracker
    d, T, R, _ = test_scan(i)
    trk = TipTracker()
    trk.reset(c.ScanHeader(scan_id=str(i), n_lines=N, n_px=T.shape[1], pixel_size_nm=d["px"], source="afm_sim"))
    recs = [trk.step(c.LineRecord.official(y, T[y], R[y], d["px"])) for y in range(N)]
    det = te.TipEventDetector({"pixel_size_nm": d["px"], "n_columns": T.shape[1]})
    ref = [det.step(y, T[y], R[y]) for y in range(N)]
    same = all(r.p_event == p and r.class_probs == tuple(q) for r, (p, q) in zip(recs, ref))
    return d, [e.line for e in trk.events], same


def tracker() -> None:
    """`TipTracker` itself on the whole final half: must give the event lines of variant c."""
    want = {d["i"]: e["c"] for d, e in pickle.loads((DATA / "b1_final.pkl").read_bytes())}
    res = pool_map(job_tracker, sorted(want))
    table([(d, e) for d, e, _ in res], "TipTracker")
    print(f"event lines as variant c: {sum(e == want[d['i']] for d, e, _ in res)}/{len(res)}; "
          f"official answer bit-equal: {sum(s for *_, s in res)}/{len(res)}")


if __name__ == "__main__":
    {"build": build, "cause": cause, "train": train_data, "fit": fit, "choose": choose, "final": final,
     "extra": extra, "tracker": tracker}[sys.argv[1]]()

"""Combined retraining (2026-12-16): no line-number inputs, warm-up instead of line 103, one level by one rule, wider coverage.

    F:/Anaconda/envs/microhack/python.exe results/track_a/d12_combined.py --lists --workers 6      only generate scans (resumable)
    F:/Anaconda/envs/microhack/python.exe results/track_a/d12_combined.py --detach --workers 8     the whole chain (resumable)
    ... --smoke          the same on small lists

Training: the present lists, the night's mixed list, the sparse list of d7_sparse.py, plus two new lists that cover the scans we
show: `spike_train` (1024 lines, cones and pillars as on the demo scene, other seeds) and `small_train` (512 x 512 scans, one
third spikes, the rest the official and sparse kinds). Coverage was widened; the level was not tuned on the demo scene. Demo
seeds 300-323 and 500-547 and the official val scans are used for no fit, level or choice.

Fixed before any result:
  Inputs     y, n_info and info_frac dropped (they carry "late in the scan, so probably damaged", a property of the generator).
  Warm-up    p = sigmoid(tree score) x (1 - exp(-(lines seen - 48) / 32)), 48 = te.LAG (distance to the reference), 32 = the
             averaging window; p_deg is its running maximum. Rows for the fit start at line 48.
  Level      `calibrate`: the smallest level at which at most 5 % of clean scans alarm, where the groups official, mixed
             recorders, and shown kinds (spikes, 512 lines) weigh one third each. One level for everything, stored in the file.
  Candidates see CANDIDATES (sparse weight and trees from the sparse round, a reduced input list from d11_ablation.py).
  Choice     lowest mean delay cost, averaged over tune, tune_sparse, dense and sparse scans of mix_choose, and small_choose;
             a reduced input list wins already if it is at most 1 % worse than the best.
  Adoption   once, against the present main alarm model_v2 at 0.88835, same scans (mix_final4, 4800 fresh, seeds from 17 million):
             missed, and missed or premature: upper 95 % limit of the change at most +3 points on dense, on sparse and on the
             organisers' scans; false alarms: the same limit on all, dense, sparse, organisers' and below 10 % on our loop;
             demo scene (72 seeds, 512 lines): against model_v1 at 0.886 at most 2 fewer found, median delay not longer,
             not more alarms on the undamaged twins.
             "Fewer misses on sparse scans, p < 0.05" is reported as its own line, not needed for adoption.
  Reported beside it, no condition: the same table and demo row against S3, the winner of d7_sparse.py (added 2026-12-16 11:12,
  after that round's verdict and before any fit of this one).
  Official val is a check only. Output: <data>/d2/combined/ (verdict.md, verdict.json, model files). The repo is not touched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import d7_sparse as s7  # first: sets the DLL folder
from d7_sparse import SPARSE_KINDS, d, is_sparse, np

from copilot.features.lines import measure_scan

te, datasets = d.te, d.datasets
LINE_INPUTS = ("y", "n_info", "info_frac")
_OLD = d.datasets.LISTS["mix_train"]["kinds"]
_SMALL = tuple(k for trio in zip(("spikes",) * 5, _OLD[:5], _OLD[5:]) for k in trio)
NEW = {  # name: first seed, scans, classes, kinds, lines
    "spike_train": (17_100_000, 2400, d.CLASSES, ("spikes",), 1024), "spike_level": (17_200_000, 480, (0,), ("spikes",), 1024),
    "small_train": (17_300_000, 4800, d.CLASSES, _SMALL, 512), "small_level": (17_400_000, 960, (0,), _SMALL, 512),
    "small_choose": (17_500_000, 960, d.CLASSES, _SMALL, 512), "mix_final4": (17_000_000, 4800, d.CLASSES, _OLD, 1024)}
NEW |= {f"smoke_{k}": (v[0] + 2_000_000, 32, *v[2:]) for k, v in NEW.items()}
for _k, (_base, _n, _classes, _kinds, _) in NEW.items():  # in every worker
    d.BASES[_k] = _base
    datasets.LISTS.setdefault(_k, {"base": _base, "n": _n, "kinds": _kinds, "classes": _classes})
NEW_ROLES = ("spike_train", "small_train", "spike_level", "small_level", "small_choose", "mix_final4")


def features(*drop: str) -> tuple:
    """(names, temporal function) without the line inputs and without the per-drop statistics or inputs named in `drop`."""
    out = {*LINE_INPUTS, *drop}
    keep = np.array([i for i, n in enumerate(te.NAMES) if n not in out and n.split(":")[-1] not in out])
    return tuple(te.NAMES[i] for i in keep), _Temporal(keep)


class _Temporal:
    def __init__(self, keep: np.ndarray) -> None:
        self.keep = keep

    def __call__(self, F: np.ndarray, px: float) -> np.ndarray:
        return te.temporal_scan(F, px)[:, self.keep]


# d11_ablation.py: without all of these together the mean delay cost is 234.1 lines, with them 234.1 to 236.9 (three refits)
DEAD = ("e8_ref", "e2_e32", "e128_long", "q32_ref", "n_tops", "n_tops_e32", "n_tops_e32_e128", "para_e32_e128", "sigma",
        "log_relief", "relief_frac", "info")
d.FEATURE_SETS["v3"] = features()
d.FEATURE_SETS["v3 reduced"] = features(*DEAD)
CANDIDATES = {"N1": dict(sparse=1.0, trees=1200, features="v3"), "N2": dict(sparse=1.0, trees=1200, features="v3 reduced")}
OUT = d.OUT / "combined"
d.MAX_OUT_GB = 6.5


# ---------------------------------------------------------------- scans

def spikes(n: int, *key: int) -> np.ndarray:
    """`copilot.mcp.real.spike_surface((n, n), 1.0, *key)`, computed only around each object (checked equal)."""
    from scipy import ndimage
    rng = np.random.default_rng(list(key))
    rough = ndimage.gaussian_filter(rng.standard_normal((n, n)), 2.0, mode="wrap")
    cells, x = max(1, round(n / 64.0)), np.arange(n) * 1.0
    pitch, out = n / cells, np.zeros((n, n))
    for iy in range(cells):
        for ix in range(cells):
            cx, cy = (ix + rng.uniform(0.3, 0.7)) * pitch, (iy + rng.uniform(0.3, 0.7)) * pitch
            rows, cols = (slice(max(0, int(v) - 13), int(v) + 14) for v in (cy, cx))
            r = np.hypot(x[cols] - cx, x[rows, None] - cy)
            height = rng.uniform(8.0, 14.0)
            shape = height * np.maximum(1.0 - r / rng.uniform(2.5, 4.0), 0.0) if rng.random() < 0.6 else height * (r <= rng.uniform(6.0, 11.0))
            np.maximum(out[rows, cols], shape, out=out[rows, cols])
    return rough * (0.15 / rough.std()) + out


def make_label(name: str, i: int) -> dict:
    """The night's label; for 512-line lists the tip schedule is drawn for 512 lines."""
    lab, n = d.make_label(name, i), NEW[name][4]
    if n != datasets.N:
        _, tips, _ = datasets._sim(fast=False)
        _, meta = tips.sample_tip_schedule(tips.CLASSES[lab["degradation_class"]], seed=lab["seed"], pixel_size_nm=lab["pixel_size_nm"], n_lines=n)
        lab |= {**meta, "fov_nm": [n * lab["pixel_size_nm"]] * 2}
    return {**lab, "n_lines": n}


def scan_of(lab: dict) -> tuple[dict, np.ndarray]:
    """(scan with truth, visibility per line) as `datasets.generate` and `build.measure_entry`, for any size and for spikes."""
    surfaces, tips, twin = datasets._sim()
    n, px, kind = lab["n_lines"], lab["pixel_size_nm"], lab["sample_category"]
    if kind == "spikes":  # lateral sizes in pixels, as in the sparse kinds
        surface = spikes(n, lab["seed"], 77).astype(np.float32)
    else:
        make = datasets.sparse_surface if kind in SPARSE_KINDS else surfaces.generate_surface
        surface = np.ascontiguousarray(make(kind, seed=lab["surface_seed"], pixel_size_nm=px)[:n, :n])
    cls = tips.CLASSES[lab["degradation_class"]]
    schedule = tips.tip_schedule(cls, lab["onset_line"], n_lines=n, **({} if cls == "clean" else lab["tip_params"]))
    scan = twin.simulate_scan(surface, schedule, px, seed=lab["seed"], line_rate_hz=lab["line_rate_hz"],
                              confounders=twin.Confounders(**lab["confounders"]))
    vis = np.zeros(n, np.float32)
    if cls != "clean":
        y0, offset = lab["onset_line"], np.array([s.z_offset_nm for s in schedule], np.float64)[:, None]
        clean = twin.dilate_rows(surface, tips.tip_schedule("clean", -1, n_lines=n), px)
        vis[y0:] = np.abs(scan["ideal"].astype(np.float64) - offset - clean)[y0:].max(axis=1)
    return scan, vis


def measure(job: tuple[str, int]) -> tuple | str:
    """`d2_mixed.measure` for the new lists."""
    t0 = time.perf_counter()
    try:
        lab = make_label(*job)
        scan, vis = scan_of(lab)
        feats = measure_scan(*d.record_scan(lab, scan), lab["pixel_size_nm"]).astype(np.float32)
        if not (np.isfinite(feats).all() and np.isfinite(vis).all()):
            raise ValueError("measurements are not finite")
    except Exception as exc:
        return f"{job[0]} {job[1]}: {type(exc).__name__}: {exc}"
    return feats, vis, lab, time.perf_counter() - t0


# ---------------------------------------------------------------- fit, score, level

def warm(n: int) -> np.ndarray:
    """Weight of p per line: how far the 32-line averages after the reference distance are filled."""
    return 1.0 - np.exp(-np.maximum(np.arange(1, n + 1) - te.LAG, 0) / 32.0)


def score(job: tuple[np.ndarray, float]) -> tuple[np.ndarray, np.ndarray]:
    """p_deg per line and final class probabilities; the older models keep their fixed first line."""
    F, px = job
    X = d.FEATURE_SETS[d._MODEL["features"]][1](F, px)
    z = te.predict(X, d._MODEL["det"])[:, 0]
    p = (te.accumulate(z, d._MODEL["smooth"]) if d._MODEL["features"] == "v1" else
         np.maximum.accumulate(warm(z.size) / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))))
    return p, te.class_probs(p[-1], te.predict(X[-1:], d._MODEL["cls"])[0])


def calibrate(groups: list[np.ndarray], far: float = 0.05) -> float:
    """Smallest level at which at most `far` of the clean scans alarm; final p_deg per group, every group weighs the same."""
    peaks = np.concatenate(groups)
    weight = np.concatenate([np.full(g.size, 1.0 / (len(groups) * g.size)) for g in groups])
    order = np.argsort(-peaks)
    allowed = int((np.cumsum(weight[order]) <= far + 1e-12).sum())
    return float(np.nextafter(peaks[order][allowed], np.inf))


def training_rows(key: str, extra: list[str]) -> dict:
    """Rows of every training list from line te.LAG on, with a sparse flag (see d7_sparse.training_rows)."""
    te.FIRST_LINE = te.LAG  # read by train._rows; this process only
    old, s7.EXTRA = d.read_chunks, extra[0]
    chain = lambda name, stop=None: (c for part in (extra if name == extra[0] else [name]) for c in old(part, stop))
    d.read_chunks = chain
    try:
        return s7.training_rows(key)
    finally:
        d.read_chunks = old


def demo_job(key: tuple) -> tuple:
    """p_deg of every model of `key[3]` on one demo scan (d10_demo_scene.py), 512 lines, with or without the change."""
    from copilot import contracts as c
    from copilot.features.lines import LineMeasurer
    from copilot.mcp.real import real_scene
    seed, broken, size, paths = key
    world = real_scene(n_lines=size, n_px=size, change_line=200 if broken else size - 1, seed=seed)(0)
    m = LineMeasurer(size, world.header.pixel_size_nm)
    F = np.stack([m.step(r.height_trace, r.height_retrace) for r in (world.step(c.Action(line=y, line_rate_hz=3.0)) for y in range(size - 1))])
    out = {}
    for name, path in paths.items():
        d.MODELS[name] = Path(path)
        d._MODEL.clear(), d._MODEL.update(d.read_model(name))
        out[name] = score((F.astype(np.float32), world.header.pixel_size_nm))[0]
    return key[:3], out


def demo(models: dict[str, tuple[Path, float]], workers: int, seeds: list[int]) -> dict:
    """Found, median delay and alarms without a change per model and size."""
    keys = [(s, b, size, {m: str(p) for m, (p, _) in models.items()}) for size in (512, 1024) for s in seeds for b in (True, False)]
    with ProcessPoolExecutor(workers) as pool:
        res = dict(pool.map(demo_job, keys))
    out = {}
    for size in (512, 1024):
        for m, (_, tau) in models.items():
            hit = np.array([np.argmax(p >= tau) if (p >= tau).any() else -1 for p in (res[s, True, size][m] for s in seeds)])
            good = hit[hit >= 200] - 200
            out[f"{m}, {size}"] = dict(found=int(good.size), early=int(((hit >= 0) & (hit < 200)).sum()), n=len(seeds),
                                       delay=float(np.median(good)) if good.size else None,
                                       clean=int(sum((res[s, False, size][m] >= tau).any() for s in seeds)))
    return out


# ---------------------------------------------------------------- chain

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=8)
    for flag in ("--smoke", "--detach", "--lists"):
        ap.add_argument(flag, action="store_true")
    a = ap.parse_args()
    if a.smoke:
        d.use_smoke()
    tag = "smoke_" if a.smoke else ""
    d.OUT = d.OUT / "combined"
    d.OUT.mkdir(exist_ok=True)
    if a.detach:
        d.__file__ = __file__  # `detach` starts the script of its module
        return d.detach([f"--hours={a.hours}", f"--workers={a.workers}", *(["--smoke"] if a.smoke else []), *(["--lists"] if a.lists else [])])
    held = d.lock()
    if held is None:
        d.log("another run is alive; this one ends")
        return 0
    start, timer = time.time(), d.watchdog(a.hours)
    d.log(f"combined round: process {os.getpid()}, {a.hours} h, {a.workers} workers, {d.job_text()}")
    try:
        chain(a, tag, start)
    except Exception:
        d.log(f"combined round FAILED\n{traceback.format_exc()}")
        return 1
    finally:
        timer.cancel()
    d.log(f"combined round: end after {(time.time() - start) / 3600:.2f} h")
    return 0


def chain(a: argparse.Namespace, tag: str, start: float) -> None:
    """Lists, fits, choice, adoption."""
    night, d.LISTS, d.measure, d._score = dict(d.LISTS), {k: tag + k for k in NEW_ROLES}, measure, score
    if not d.build_lists(a.workers, start + 3600 * (a.hours - 0.7)):
        raise RuntimeError("the lists are not complete; start again")
    if a.lists:
        return
    d.LISTS = night
    d.MODELS["C"] = d.MODELS["v1"].with_name("model_v2.npz")
    rows, last = None, None
    for name, spec in CANDIDATES.items():
        path = d.OUT / f"model_{name}.npz"
        if path.exists():
            d.log(f"{path.name} exists, skipped")
            continue
        if spec["features"] != last:
            rows, last = None, spec["features"]  # frees the old rows first
            rows = training_rows(last, [tag + k for k in ("sparse_train", "spike_train", "small_train")])
        t0 = time.time()
        d.write_model(path, s7.fit_candidate(rows, spec), rows["names"], spec)
        d.log(f"fit {name}: {time.time() - t0:.0f} s, {spec}, peak {d.n1.peak_gb():.1f} GB")
    rows = None
    mix = d.LISTS["choose"]
    sets = {**d.choosing_sets(), **{tag + k: d.load_set(tag + k) for k in ("spike_level", "small_level", "small_choose")}}
    table, level = {}, {}
    for m in CANDIDATES:
        res = d.score_sets("choose", m, sets, a.workers)
        top = lambda *names: np.concatenate([res[n]["p"][:, -1] for n in names])
        level[m] = calibrate([top(*d.train.CLEAN_LISTS), top(d.LISTS["level"]), top(tag + "spike_level", tag + "small_level")])
        sp = is_sparse(res[mix]["labels"])
        t = {k: d.stats(res[k], level[m]) for k in (*d.OFFICIAL_TUNE, tag + "small_choose")}
        t |= {"mixed dense": d.stats(res[mix], level[m], ~sp), "mixed sparse": d.stats(res[mix], level[m], sp)}
        groups = {"official": top(*d.train.CLEAN_LISTS), "mixed": top(d.LISTS["level"]), "spikes": top(tag + "spike_level"), "512 lines": top(tag + "small_level")}
        cost = float(np.mean([v["mean"] for v in t.values() if v["mean"] is not None]))
        table[m] = dict(cost=cost, level=level[m], far={k: float((v >= level[m]).mean()) for k, v in groups.items()}, tables=t)
        d.log(f"choice: {m} level {level[m]:.5f}, mean cost {cost:.1f} (" + ", ".join(f"{k} {v['mean']}" for k, v in t.items()) + f"), false alarms {table[m]['far']}")
    best = min(table.values(), key=lambda r: r["cost"])["cost"]
    size = lambda m: len(d.FEATURE_SETS[CANDIDATES[m]["features"]][0])
    chosen = min((m for m in table if table[m]["cost"] <= 1.01 * best), key=lambda m: (size(m), table[m]["cost"]))
    d.write_json(d.OUT / "choice.json", {"chosen": chosen, "models": table})
    d.log(f"chosen {chosen}")
    with np.load(d.OUT / f"model_{chosen}.npz") as z:
        d.n1.save(d.OUT / "model_chosen.npz", **{**dict(z), "tau": level[chosen]})
    final = tag + "mix_final4"
    sets = {final: d.load_set(final), "val": d.n1.official("val", a.workers)}
    if not a.smoke:
        d.MODELS["S3"] = d.OUT.parent / "sparse" / "model_S3.npz"
    sparse_tau = {} if a.smoke else {"S3": json.loads((d.OUT.parent / "sparse" / "verdict.json").read_text())["levels"]["S3"]["pooled"]}
    P = {m: d.score_sets("final", m, sets, a.workers) for m in ("v1", "C", *sparse_tau, chosen)}
    tau = {"v1": 0.886, "C": 0.88835, **sparse_tau, chosen: level[chosen]}
    lines, q = s7.compare(("model_v2", P["C"][final]["p"], tau["C"]), (chosen, P[chosen][final]["p"], tau[chosen]), sets[final][1])
    show = demo({**{m: (d.MODELS[m], tau[m]) for m in ("v1", "C", *sparse_tau)}, chosen: (d.OUT / f"model_{chosen}.npz", tau[chosen])},
                a.workers, [300, 301] if a.smoke else [*range(300, 324), *range(500, 548)])
    if not a.smoke:  # the users' rule for the demo scene counts these 48
        only = demo({chosen: (d.OUT / f"model_{chosen}.npz", tau[chosen])}, a.workers, list(range(500, 548)))
        show |= {f"{k} lines, seeds 500-547 only": v for k, v in only.items()}
    new, old = show[f"{chosen}, 512"], show["v1, 512"]
    up = lambda g, w: q[g][w]["hi"] <= s7.MARGIN
    rule = {f"{g}: {w} up by at most 3 points": up(g, w) for g in ("dense", "sparse", "organisers") for w in ("missed", "failed")}
    rule |= {f"{g}: false alarms up by at most 3 points": up(g, "false alarms") for g in ("all", "dense", "sparse", "organisers")}
    rule |= {"loop: false alarms below 10 %": q["loop"]["false alarms"]["new"] < 0.1 * q["loop"]["false alarms"]["n"],
             "demo: at most 2 fewer found than model_v1": new["found"] >= old["found"] - 2,
             "demo: median delay not longer than model_v1": new["delay"] is not None and new["delay"] <= (old["delay"] or 0),
             "demo: not more alarms without a change than model_v1": new["clean"] <= old["clean"]}
    sparse = {w: q["sparse"][w]["new"] < q["sparse"][w]["old"] and q["sparse"][w]["p"] < 0.05 for w in ("missed", "failed")}
    ok = all(rule.values())
    val = {m: d.n1.numbers(P[m]["val"], tau[m]) for m in P}
    out = [f"# Combined retraining, {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"**Candidate {chosen} at {tau[chosen]:.5f}: {'adoption rule met' if ok else 'adoption rule NOT met, model_v2 stays'}.** Sparse scans: "
           f"fewer missed {'yes' if sparse['missed'] else 'no'}, fewer missed or premature {'yes' if sparse['failed'] else 'no'} (p < 0.05).", "",
           *(f"- {'holds' if v else 'FAILS'}: {k}" for k, v in rule.items()), "", *lines, "", "Against model_v1:", "",
           *s7.compare(("model_v1", P["v1"][final]["p"], 0.886), (chosen, P[chosen][final]["p"], tau[chosen]), sets[final][1])[0], "",
           *(x for m in sparse_tau for x in ["Against S3, the winner of the sparse round (reported, no condition):", "",
             *s7.compare((m, P[m][final]["p"], tau[m]), (chosen, P[chosen][final]["p"], tau[chosen]), sets[final][1])[0], ""]),
           "| Demo scene: model, lines | found | too early | median delay | alarms without a change |", "|---|---|---|---|---|",
           *(f"| {k} | {v['found']} of {v['n']} | {v['early']} | {v['delay']} | {v['clean']} of {v['n']} |" for k, v in show.items()), "",
           "Official val, check only, each model at this one level: " + json.dumps(val)]
    (d.OUT / "verdict.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    d.write_json(d.OUT / "verdict.json", dict(chosen=chosen, adopted=ok, level=tau[chosen], rule=rule, sparse_better=sparse, numbers=q, demo=show, val=val))
    d.log("verdict: " + out[2])


if __name__ == "__main__":
    raise SystemExit(main())

"""End-to-end pipeline: frames -> merged hkl + per-frame report."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np

from . import ambiguity, index, io, merge, pseudosym, quality, signal, validity
from .config import Cell, Experiment


@dataclass
class Params:
    nstrong: int = 14
    rtol: float = 0.03
    atol_deg: float = 2.5
    tol_px: float = 3.0
    min_spots: int = 6
    merge_symmetry: str = "metric"     # "metric" (exact lattice symmetry, 2/m) or "friedel"
    lorentz: bool = True
    max_s_ratio: float = 0.9
    dyn_angle_deg: float = 2.0
    dyn_weight: float = 0.5
    min_stability: float = 0.6         # frames below are left out of the merge
    glide: str = "c"                   # glide rule that fixes the global setting ("none": geometry only)
    jobs: int = 0                      # 0: all cores


@dataclass
class FrameResult:
    frame: str
    path: str
    quality: quality.QualityReport
    indexing: index.Indexing | None = None
    table: signal.IntensityTable | None = None
    error: str = ""


@dataclass
class Session:
    cell: Cell
    exp: Experiment
    params: Params
    op: np.ndarray
    ops: list
    metric_group: list
    merge_group: list
    results: dict = field(default_factory=dict)       # frame -> FrameResult
    calibration: dict = field(default_factory=dict)
    decisions: dict = field(default_factory=dict)     # frame -> ambiguity.Decision
    amb_info: dict = field(default_factory=dict)
    merged: merge.Merged | None = None
    stats: dict = field(default_factory=dict)
    excluded: dict = field(default_factory=dict)      # frame -> reason (set by finalize)
    manual_excluded: dict = field(default_factory=dict)   # frame -> reason (set by the agent)
    merge_input: tuple | None = None                  # (frames, keys, Observations) of the last merge
    feedback: dict = field(default_factory=dict)      # acquisition feedback (feedback.py)
    timings: dict = field(default_factory=dict)


def process_frame(path, cell: Cell, exp: Experiment, op, group, params: Params,
                  scale0: float = 1.0, integrate: bool = True, overrides: dict | None = None,
                  fid: str | None = None) -> FrameResult:
    if isinstance(path, tuple):            # (path, frame id) from index_all
        path, fid = path
    fid = fid or io.frame_id(path)
    p = {**params.__dict__, **(overrides or {})}
    try:
        im = io.read_frame(path)
        sp = quality.find_spots(im, exp)
        qr = quality.assess(fid, im, sp, p["min_spots"])
        res = FrameResult(fid, str(path), qr)
        if not qr.keep:
            return res
        res.indexing = index.index_frame(fid, sp.xy, sp.intensity, sp.center, cell, exp, group, op,
                                         scale0=scale0, nstrong=p["nstrong"], rtol=p["rtol"],
                                         atol_deg=p["atol_deg"], tol_px=p["tol_px"])
        if integrate and res.indexing.ok:
            res.table = signal.integrate(im, res.indexing, sp.xy, cell, exp)
        return res
    except Exception as e:                     # one bad frame must not stop the run
        msg = " ".join(f"{type(e).__name__}: {e}".split())[:200]
        dummy = quality.QualityReport(fid, False, f"error: {msg}", 0, np.nan, np.nan, np.nan, np.nan)
        return FrameResult(fid, str(path), dummy, error=repr(e))


def _map(fn, items, jobs):
    jobs = jobs or os.cpu_count() or 1
    if jobs == 1 or len(items) < 4:
        return [fn(x) for x in items]
    try:
        with ProcessPoolExecutor(min(jobs, 61)) as ex:     # 61: Windows limit
            return list(ex.map(fn, items, chunksize=max(1, len(items) // (jobs * 8))))
    except Exception as e:      # broken pool (memory, spawn problems): finish in this process
        print(f"warning: parallel run failed ({type(e).__name__}: {e}); continuing with one process",
              file=sys.stderr)
        return [fn(x) for x in items]


def new_session(cell: Cell, exp: Experiment, params: Params) -> Session:
    ops = pseudosym.detect(cell, exp=exp)
    if not ops:
        raise RuntimeError("no pseudo-symmetry found for this cell: indexing is not ambiguous")
    mg = pseudosym.metric_symmetry(cell)
    gg = mg if params.merge_symmetry == "metric" else pseudosym.friedel_group()
    return Session(cell, exp, params, ops[0].matrix, ops, mg, gg)


def index_all(s: Session, paths, log=print) -> None:
    paths = list(paths)
    items = list(zip(paths, io.unique_ids(paths)))
    t0 = time.time()
    f1 = partial(process_frame, cell=s.cell, exp=s.exp, op=s.op, group=s.metric_group,
                 params=s.params, scale0=1.0, integrate=False)
    first = _map(f1, items, s.params.jobs)
    s.calibration = signal.self_calibrate([r.indexing for r in first if r.indexing])
    log(f"pass 1: {sum(1 for r in first if r.indexing and r.indexing.ok)}/{len(first)} frames indexed, "
        f"global scale {s.calibration['scale']:.4f} ({time.time() - t0:.0f} s)")
    t1 = time.time()
    f2 = partial(process_frame, cell=s.cell, exp=s.exp, op=s.op, group=s.metric_group,
                 params=s.params, scale0=s.calibration["scale"], integrate=True)
    for r in _map(f2, items, s.params.jobs):
        s.results[r.frame] = r
    s.timings = {"pass1_s": t1 - t0, "pass2_s": time.time() - t1}
    ok = sum(1 for r in s.results.values() if r.table is not None)
    log(f"pass 2: {ok} frames indexed and integrated ({time.time() - t1:.0f} s)")


def rerun_frame(s: Session, frame: str, **overrides) -> FrameResult:
    old = s.results[frame]
    r = process_frame(old.path, s.cell, s.exp, s.op, s.metric_group, s.params,
                      scale0=s.calibration.get("scale", 1.0), integrate=True, overrides=overrides,
                      fid=frame)
    s.results[frame] = r
    return r


def finalize(s: Session, log=print) -> None:
    p = s.params
    s.excluded = dict(s.manual_excluded)
    tables = [r.table for r in s.results.values() if r.table is not None and r.frame not in s.excluded]
    geometry = {}
    for r in s.results.values():
        ix = r.indexing
        if ix is not None and ix.ok and np.isfinite(ix.rms_px) and ix.rms_px > 0:
            geometry[r.frame] = (ix.chi2, ix.chi2_alt, ix.rms_px ** 2)
    decs, info = ambiguity.resolve(tables, s.op, s.merge_group, geometry=geometry)
    s.decisions = {d.frame: d for d in decs}
    s.amb_info = info
    use = {}
    for f, d in s.decisions.items():
        if not np.isfinite(d.stability):
            s.excluded.setdefault(f, f"too few reflections shared with other frames ({d.n_overlap})")
        elif not (d.stability >= p.min_stability):
            s.excluded.setdefault(f, f"unstable A/B decision (bootstrap {d.stability:.2f})")
        elif d.margin < 0:
            s.excluded.setdefault(f, f"A/B choice not backed by its own data (margin {d.margin:.2f})")
        elif f not in s.excluded:
            use[f] = d.flip
    dyn = {r.frame: (r.indexing.zone_angle_deg < p.dyn_angle_deg) for r in s.results.values()
           if r.indexing is not None and r.indexing.ok}
    frames, keys, obs = merge.collect(tables, use, s.op, s.merge_group, s.exp, p.lorentz,
                                      p.max_s_ratio, dyn, p.dyn_weight)
    if obs is None or len(frames) == 0:
        s.merged, s.stats, s.merge_input = None, {"note": "nothing to merge"}, None
        _feedback(s, log)
        return
    merged = merge.scale_and_merge(frames, keys, obs)
    setting = {}
    if p.glide != "none":
        setting = validity.setting_check(merged.hkl, merged.I, merged.sigma, s.op, s.merge_group, p.glide)
        if setting.get("flip_all"):
            # every frame takes the other labelling: same data, conventional axes
            for d in s.decisions.values():
                d.flip = not d.flip
            use = {f: not v for f, v in use.items()}
            s.amb_info["n_flipped"] = int(sum(d.flip for d in s.decisions.values()))
            s.amb_info["relabelled_by"] = f"{p.glide}-glide absences"
            frames, keys, obs = merge.collect(tables, use, s.op, s.merge_group, s.exp, p.lorentz,
                                              p.max_s_ratio, dyn, p.dyn_weight)
            merged = merge.scale_and_merge(frames, keys, obs)
            after = validity.setting_check(merged.hkl, merged.I, merged.sigma, s.op, s.merge_group, p.glide)
            setting = {**after, "flipped_all": True, "z_before": setting["z"]}
            log(f"global setting: {p.glide}-glide absences favour relabelling every frame "
                f"(z = {setting['z_before']:.1f}); all frames relabelled")
    s.merge_input = (frames, keys, obs)
    s.merged = merged
    s.stats = merge_stats(frames, keys, obs, s.merged, s.cell, s.merge_group)
    if setting:
        s.stats["setting"] = setting
    log(f"merged {s.stats['n_observations']} observations from {len(frames)} frames into "
        f"{s.stats['n_unique']} unique reflections, CC1/2 {s.stats['cc_half']['cc_half']:.3f}, "
        f"completeness {s.stats['completeness']['completeness'] * 100:.1f} %")
    _feedback(s, log)


def merge_stats(frames, keys, obs, merged: merge.Merged, cell: Cell, group) -> dict:
    gmax = float(np.nanmax(merged.g)) if merged.g.size else 1.0
    isig = merged.I / merged.sigma
    return {
        "cc_half": validity.cc_half(frames, keys, obs, merged.scales),
        "completeness": validity.completeness(merged.hkl, merged.g, cell, group, gmax),
        "theta_check": validity.theta_check(cell, gmax),
        "n_observations": int(len(obs.I)),
        "n_unique": int(len(merged.I)),
        "mean_multiplicity": float(np.mean(merged.multiplicity)),
        "mean_i_over_sigma": float(np.nanmean(isig)),
        "median_i_over_sigma": float(np.nanmedian(isig)),
        "frames_merged": len(frames),
    }


def remerge(report_dir, hkl_path, cell: Cell, exp: Experiment, params: Params, log=print) -> dict:
    """Scale and merge again from a finished run's frames.csv and unmerged.csv; no frames needed.

    The run's A/B decisions and exclusions are kept as recorded (unmerged.csv already holds
    each frame's hkl in the chosen indexing), so only scaling, merging and the merged-data
    statistics are repeated. Values come from the CSV files, rounded to 3 decimals, so the
    numbers can differ from the original run in the last digits. Rewrites the HKL file,
    report.json and report.md; the figures are left as they are.
    """
    from types import SimpleNamespace
    report_dir = Path(report_dir)
    with open(report_dir / "frames.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    use = {r["frame"]: False for r in rows if r.get("ab_choice") and not r.get("excluded")}
    dyn = {r["frame"]: num(r.get("zone_angle_deg")) < params.dyn_angle_deg for r in rows}
    cols = {}
    with open(report_dir / "unmerged.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["frame"] in use:
                cols.setdefault(r["frame"], []).append(r)
    tables = []
    for f, rs in sorted(cols.items()):
        tables.append(SimpleNamespace(
            frame=f,
            hkl=np.array([[int(r["h"]), int(r["k"]), int(r["l"])] for r in rs], dtype=int),
            I=np.array([num(r["I"]) for r in rs]), sigma=np.array([num(r["sigma"]) for r in rs]),
            g=np.array([num(r["g"]) for r in rs]), s_ratio=np.array([num(r["s_ratio"]) for r in rs])))
    s = new_session(cell, exp, params)
    frames, keys, obs = merge.collect(tables, use, s.op, s.merge_group, exp, params.lorentz,
                                      params.max_s_ratio, dyn, params.dyn_weight)
    if obs is None or not frames:
        raise RuntimeError(f"nothing to merge from {report_dir}")
    merged = merge.scale_and_merge(frames, keys, obs)
    summ = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    setting = {}
    if params.glide != "none":
        setting = validity.setting_check(merged.hkl, merged.I, merged.sigma, s.op, s.merge_group, params.glide)
        if setting.get("flip_all"):
            use = {f: True for f in use}
            frames, keys, obs = merge.collect(tables, use, s.op, s.merge_group, exp, params.lorentz,
                                              params.max_s_ratio, dyn, params.dyn_weight)
            merged = merge.scale_and_merge(frames, keys, obs)
            after = validity.setting_check(merged.hkl, merged.I, merged.sigma, s.op, s.merge_group, params.glide)
            setting = {**after, "flipped_all": True, "z_before": setting["z"]}
            _relabel_csv(report_dir, rows, s.op)
            amb = summ.setdefault("ambiguity", {})
            amb["n_flipped"] = sum(1 for r in rows if r.get("ab_choice") == "P h")
            amb["relabelled_by"] = f"{params.glide}-glide absences"
            log(f"global setting: {params.glide}-glide absences favour relabelling every frame "
                f"(z = {setting['z_before']:.1f}); all frames relabelled")
    stats = merge_stats(frames, keys, obs, merged, cell, s.merge_group)
    if setting:
        stats["setting"] = setting
    Path(hkl_path).parent.mkdir(parents=True, exist_ok=True)
    factor = merge.write_hklf4(hkl_path, merged)
    summ["merging"] = _clean(stats)
    summ.setdefault("outputs", {})["hkl"] = str(hkl_path)
    summ["outputs"]["hkl_scale_factor"] = factor
    summ["remerged_from_csv"] = True
    (report_dir / "report.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    from .report import markdown
    (report_dir / "report.md").write_text(markdown(summ, rows), encoding="utf-8")
    log(f"re-merged {stats['n_observations']} observations from {len(frames)} frames into "
        f"{stats['n_unique']} unique reflections, CC1/2 {stats['cc_half']['cc_half']:.3f}, "
        f"median I/sigma {stats['median_i_over_sigma']:.2f}")
    return stats


def _relabel_csv(report_dir: Path, rows: list[dict], op) -> None:
    """Apply P to every frame in frames.csv and unmerged.csv (after a global relabelling)."""
    for r in rows:
        if r.get("ab_choice"):
            r["ab_choice"] = "h" if r["ab_choice"] == "P h" else "P h"
    with open(report_dir / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    src, tmp = report_dir / "unmerged.csv", report_dir / "unmerged.csv.tmp"
    op = np.asarray(op, dtype=int)
    with open(src, newline="", encoding="utf-8") as fi, open(tmp, "w", newline="", encoding="utf-8") as fo:
        rd = csv.reader(fi)
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(next(rd))
        for f, h, k, l, *rest in rd:
            H = op @ np.array([int(h), int(k), int(l)])
            rest[-1] = "0" if rest[-1] == "1" else "1"
            w.writerow([f, *(str(int(v)) for v in H), *rest])
    os.replace(tmp, src)


def _feedback(s: Session, log=print) -> None:
    """Acquisition feedback; never allowed to stop the run."""
    from . import feedback
    try:
        s.feedback = feedback.analyse(s)
        for line in s.feedback.get("recommendations", []):
            log("feedback: " + line)
    except Exception as e:
        s.feedback = {"error": f"{type(e).__name__}: {e}"}
        log(f"feedback skipped ({type(e).__name__}: {e})")


# ---------------------------------------------------------------- outputs
def frame_rows(s: Session) -> list[dict]:
    rows = []
    for f in sorted(s.results):
        r = s.results[f]
        row = {"frame": f, "keep": r.quality.keep, "quality": r.quality.reason,
               "n_spots": r.quality.n_spots}
        if r.indexing is not None:
            row.update(r.indexing.summary())
        if r.table is not None:
            snr = r.table.I / r.table.sigma
            row.update({"n_integrated": len(r.table), "n_isig3": int((snr > 3).sum()),
                        "profile_sigma_px": r.table.profile_sigma})
        d = s.decisions.get(f)
        if d is not None:
            row.update({"ab_choice": "P h" if d.flip else "h", "ab_margin": d.margin,
                        "ab_confidence": d.confidence, "ab_stability": d.stability,
                        "ab_overlap": d.n_overlap, "rho_chosen": d.rho_chosen, "rho_other": d.rho_other,
                        "cos_chosen": d.cos_chosen, "cos_other": d.cos_other,
                        "spearman_chosen": d.spearman_chosen, "spearman_other": d.spearman_other,
                        "scale_factor": s.merged.scales.get(f) if s.merged else None})
        idxs = r.indexing.summary() if r.indexing is not None else {}
        row["flags"] = ";".join(validity.frame_flags(idxs, d, s.params.dyn_angle_deg)) if r.indexing else ""
        row["excluded"] = s.excluded.get(f, "")
        rows.append(row)
    return rows


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def summary(s: Session) -> dict:
    rows = frame_rows(s)
    n = len(rows)
    kept = [r for r in rows if r["keep"]]
    idx = [r for r in rows if r.get("indexed_ok")]
    return _clean({
        "cell": {"a": s.cell.a, "b": s.cell.b, "c": s.cell.c, "alpha": s.cell.alpha,
                 "beta": s.cell.beta, "gamma": s.cell.gamma},
        "experiment": {"wavelength": s.exp.wavelength, "calibration": s.exp.calibration,
                       "precession_deg": s.exp.precession_deg},
        "pseudo_symmetry": [{"operator": o.describe(), "matrix": o.matrix.tolist(),
                             "metric_distortion": o.distortion, "max_shift_px": o.max_shift_px}
                            for o in s.ops],
        "merge_symmetry": s.params.merge_symmetry, "lorentz_correction": s.params.lorentz,
        "frames": {"total": n, "kept_by_quality_gate": len(kept), "indexed": len(idx),
                   "with_ab_decision": len(s.decisions), "excluded_from_merge": len(s.excluded)},
        "indexing": {
            "median_rms_px": float(np.median([r["rms_px"] for r in idx])) if idx else None,
            "median_indexed_fraction": float(np.median([r["n_indexed"] / r["n_spots"] for r in idx])) if idx else None,
            "median_chance_corrected": float(np.median([r["chance_corrected"] for r in idx])) if idx else None,
        },
        "calibration": s.calibration,
        "ambiguity": {**s.amb_info,
                      "median_margin": float(np.median([d.margin for d in s.decisions.values()])) if s.decisions else None,
                      "median_stability": float(np.median([d.stability for d in s.decisions.values()])) if s.decisions else None},
        "merging": s.stats,
        "acquisition_feedback": s.feedback,
        "timings_s": s.timings,
    })


def write_outputs(s: Session, hkl_path, report_dir) -> dict:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    if s.merged is not None:
        Path(hkl_path).parent.mkdir(parents=True, exist_ok=True)
        out["hkl_scale_factor"] = merge.write_hklf4(hkl_path, s.merged)
        out["hkl"] = str(hkl_path)
    rows = frame_rows(s)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k != "frame", k))
    with open(report_dir / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r.get(c) is None else r.get(c) for c in cols])
    with open(report_dir / "unmerged.csv", "w", encoding="utf-8") as fh:
        fh.write("frame,h,k,l,I,sigma,g,s_ratio,observed,reindexed\n")
        for f, r in sorted(s.results.items()):
            t = r.table
            if t is None:
                continue
            d = s.decisions.get(f)
            flip = bool(d and d.flip)
            H = t.hkl @ s.op.T if flip else t.hkl
            for h, I, sg, g, sr, ob in zip(H, t.I, t.sigma, t.g, t.s_ratio, t.observed):
                fh.write(f"{f},{h[0]},{h[1]},{h[2]},{I:.3f},{sg:.3f},{g:.4f},{sr:.3f},{int(ob)},{int(flip)}\n")
    summ = summary(s)
    summ["outputs"] = {**out, "frames_csv": str(report_dir / "frames.csv"),
                       "unmerged_csv": str(report_dir / "unmerged.csv")}
    with open(report_dir / "report.json", "w", encoding="utf-8") as fh:
        json.dump(summ, fh, indent=2)
    from .report import markdown
    (report_dir / "report.md").write_text(markdown(summ, rows), encoding="utf-8")
    try:
        from .report import plots, plots_feedback
        plots(s, rows, report_dir)
        plots_feedback(s, report_dir)
    except ImportError:
        pass                                    # matplotlib not installed: no figure
    except Exception as e:                      # a figure must never stop the run
        warnings.warn(f"summary.png not written: {e}")
    return summ


def run(frames_dir, cell: Cell, exp: Experiment, params: Params, hkl_path, report_dir,
        log=print) -> Session:
    paths = io.list_frames(frames_dir)
    if not paths:
        raise FileNotFoundError(f"no .tif/.tiff frames in {frames_dir}")
    s = new_session(cell, exp, params)
    log(f"{len(paths)} frames; pseudo-symmetry: " +
        ", ".join(f"{o.describe()} (metric distortion {o.distortion:.4f}, up to {o.max_shift_px:.2f} px)"
                  for o in s.ops))
    index_all(s, paths, log)
    finalize(s, log)
    write_outputs(s, hkl_path, report_dir)
    return s

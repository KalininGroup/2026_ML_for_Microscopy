"""Overnight job: refit noise and bootstrap intervals of track A's official numbers, for both result cases.

Run from the repo root (resumable: a finished phase is skipped):
    F:/Anaconda/envs/microhack/python.exe results/track_a/n1_refit_ci.py --hours 8
    ... --phases 0        only these phases (default 0 1 2 3 4 5)
    ... --summary         only rewrite summary.md from the finished phases

Phase k refits detection and class trees as `copilot.detect.train` does (same lists and hyperparameters, the stored
model's smoothing, no new smoothing choice), with the training rows shifted to row phase k (`train._rows`). Phase 0
must reproduce `model_v1.npz`. Nothing here writes into copilot/detect.

Alarm levels, each chosen per model without val (except the practice convention):
  case 1    smallest tau with 0.82 x FAR(analytic clean) + 0.18 x FAR(non-analytic official train clean) <= 5 %
  case 2    median over 300 draws of the highest final p_deg of 10 held-back clean scans (7 analytic + 3 sparse)
  practice  `metrics.calibrate_threshold` on val's clean scans
Cases 1 and 2 are rounded up to 3 decimals, as the published 0.971 / 0.886.

Output in ../HackathonNSF_ext/copilot_data/n1/: model_k.npz, phase_k.npz (p_deg per line, final class
probabilities, JSON report; its existence marks the phase as done), stored.npz (same for model_v1.npz),
summary.md, n1.log.
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")  # inherited by the scoring workers

import argparse
import json
import math
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np
import psutil

from copilot.detect import tip_event as te
from copilot.detect import train
from copilot.features.build import DATA, load
from copilot.features.lines import measure_scan

OUT = DATA / "n1"
KEYS = ("feat", "thr", "left", "right", "value", "roots", "base")
CASES = ("case1", "case2", "practice")
TITLE = {"case1": "Case 1 (FAR <= 5 % on the official mix)", "case2": "Case 2 (our best)",
         "practice": "Practice convention (tau from val's clean scans)"}
W_ANALYTIC = 0.82  # official share of analytic scans
N_BOOT = 2000
_MODEL: dict = {}


def log(text: str) -> None:
    """Print and append to n1.log with a timestamp."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
    print(line, flush=True)
    with open(OUT / "n1.log", "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def save(path: Path, **arrays) -> None:
    """np.savez_compressed, atomically: an interrupted write leaves no finished-looking file."""
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(partial, path)


def peak_gb() -> float:
    """Peak committed memory of this process so far in GB (Windows; unlike the working set, paging does not hide it)."""
    return psutil.Process().memory_info().peak_pagefile / 2**30


# ---------------------------------------------------------------- scans to score

def _measure(entry: dict) -> np.ndarray:
    t, r, info = scoring.load_scan(entry)
    return measure_scan(t, r, float(info["pixel_size_nm"])).astype(np.float32)


def official(split: str, workers: int) -> tuple[list[np.ndarray], list[dict]]:
    """Measurements and labels of val (all scans) or of the official train split's clean scans; cached."""
    cache = OUT / f"official_{split}.npz"
    if not cache.exists():
        entries = [e for e in scoring.load_entries(split) if split == "val" or e["labels"]["degradation_class"] == 0]
        with ProcessPoolExecutor(workers) as pool:
            F = list(pool.map(_measure, entries))
        save(cache, labels=json.dumps([e["labels"] for e in entries]), **{f"F{i}": f for i, f in enumerate(F)})
    with np.load(cache) as a:
        labels = json.loads(str(a["labels"]))
        return [a[f"F{i}"] for i in range(len(labels))], labels


def scoring_sets(workers: int) -> dict[str, tuple]:
    """name -> (measurements per scan, labels). Clean lists: second halves, never used for fitting."""
    sets = {}
    for name in train.CLEAN_LISTS:
        F, _, lab = load(name)
        half = len(lab) // 2
        sets[name] = (F[half:].copy(), lab[half:])
    for name in train.TUNE_LISTS:
        F, _, lab = load(name)
        sets[name] = (F, lab)
    sets["train_clean"] = official("train", workers)
    sets["val"] = official("val", workers)
    return sets


# ---------------------------------------------------------------- scoring

def _init(model: dict) -> None:
    _MODEL.update(model)


def _score(job: tuple[np.ndarray, float]) -> tuple[np.ndarray, np.ndarray]:
    F, px = job
    p, final = train.run(F[None], [{"pixel_size_nm": px}], _MODEL)
    return p[0], final[0]


def score_all(model: dict, workers: int) -> dict[str, dict]:
    """p_deg per line, final class probabilities and labels of every scoring set under one model."""
    sets = scoring_sets(workers)
    out = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(model,)) as pool:
        for name, (F, labels) in sets.items():
            res = list(pool.map(_score, [(F[i], float(lab["pixel_size_nm"])) for i, lab in enumerate(labels)],
                                chunksize=8))
            out[name] = {"p": [r[0] for r in res], "final": np.array([r[1] for r in res]), "labels": labels}
    return out


def up3(x: float) -> float:
    """Round up to 3 decimals (the false-alarm rule still holds)."""
    return math.ceil(x * 1000 - 1e-9) / 1000


def taus(res: dict[str, dict]) -> dict[str, float]:
    """Alarm level per case; the unrounded values of cases 1 and 2 under key + "_exact"."""
    top = {k: np.array([p[-1] for p in res[k]["p"]]) for k in res}
    off_analytic = np.array([lab["sample_source"] == "analytic" for lab in res["train_clean"]["labels"]])
    a = np.r_[top["clean_calib"], top["train_clean"][off_analytic]]
    n = top["train_clean"][~off_analytic]
    assert a.size and n.size
    for c1 in np.nextafter(np.sort(np.r_[0.0, a, n]), 2):  # the rate only drops just above a score
        if W_ANALYTIC * (a >= c1).mean() + (1 - W_ANALYTIC) * (n >= c1).mean() <= 0.05:
            break
    pool = np.r_[top["clean_calib"], top["clean_sparse"]]
    src = np.array([lab["sample_source"] == "analytic" for k in ("clean_calib", "clean_sparse")
                    for lab in res[k]["labels"]])
    rng = np.random.default_rng(0)
    draws = [np.r_[rng.choice(np.flatnonzero(src), 7, replace=False), rng.choice(np.flatnonzero(~src), 3, replace=False)]
             for _ in range(300)]
    c2 = float(np.median([np.nextafter(pool[d].max(), 2) for d in draws]))
    clean = np.array([lab["degradation_class"] == 0 for lab in res["val"]["labels"]])
    return {"case1": up3(float(c1)), "case2": up3(c2), "practice": practice_tau(top["val"][clean]),
            "case1_exact": float(c1), "case2_exact": c2}


def practice_tau(peaks: np.ndarray) -> float:
    """The organisers' calibration on the given clean scans."""
    scoring._setup_path()
    from evaluation import metrics
    return metrics.calibrate_threshold(peaks)


def numbers(s: dict, tau: float, pick: np.ndarray | None = None) -> dict[str, float]:
    """Official numbers of one set at tau; `pick` selects (repeats) scans."""
    pick = np.arange(len(s["labels"])) if pick is None else pick
    labels = [dict(s["labels"][i], scan_id=f"{n}_{s['labels'][i]['scan_id']}") for n, i in enumerate(pick)]
    r = train.evaluate(np.stack([s["p"][i] for i in pick]), s["final"][pick], labels, tau)
    o, lat = r["trigger_outcomes_degraded"], r["latency_lines"]
    return {"far": r["false_alarm_rate_clean"], "missed": o["missed"], "premature": o["premature"],
            "lat_med": lat["median"], "lat_mean": lat["mean"], "f1": r["macro_f1"]}


def report(res: dict[str, dict]) -> dict:
    """Levels and numbers per case: official val, and `tune` / `tune_sparse` at the case 1 and 2 levels."""
    t = taus(res)
    return {"taus": t, "val": {c: numbers(res["val"], t[c]) for c in CASES},
            **{name: {c: numbers(res[name], t[c]) for c in CASES[:2]} for name in train.TUNE_LISTS}}


def write_result(path: Path, res: dict[str, dict], rep: dict) -> None:
    """Scores (full curves for val and the tune lists, last value for the clean sets) and the report as JSON."""
    arrays = {}
    for name, s in res.items():
        full = name == "val" or name in train.TUNE_LISTS
        arrays[f"{name}_p"] = np.stack(s["p"]) if full else np.array([p[-1] for p in s["p"]])
        arrays[f"{name}_final"] = s["final"]
        arrays[f"{name}_ids"] = np.array([lab["scan_id"] for lab in s["labels"]])
    save(path, report=json.dumps(rep), **arrays)


def read_report(path: Path) -> dict:
    """The JSON report of a result file."""
    with np.load(path) as a:
        return json.loads(str(a["report"]))


# ---------------------------------------------------------------- phases

def run_stored(workers: int) -> None:
    """Score `model_v1.npz` once, the same way as the refits."""
    t0 = time.time()
    res = score_all(te.load_model(te.MODEL.with_name("model_v1.npz")), workers)
    rep = report(res) | {"seconds": time.time() - t0}
    write_result(OUT / "stored.npz", res, rep)
    log(f"stored model: {rep['seconds']:.0f} s, taus {rep['taus']}")


def run_phase(k: int, workers: int) -> None:
    """Refit at row phase k, write the model, score it, write phase_k.npz."""
    t0 = time.time()
    log(f"phase {k}: start, {psutil.virtual_memory().available / 2**30:.1f} GB RAM free")
    stored = te.load_model(te.MODEL.with_name("model_v1.npz"))
    F, vis, labels, _, _ = train._data()
    model = train.fit(F, vis, labels, phase=k)
    del F, vis
    model["smooth"] = stored["smooth"]
    same = {part: all(np.array_equal(x, y) for x, y in zip(model[part], stored[part])) for part in ("det", "cls")}
    save(OUT / f"model_{k}.npz", names="|".join(te.NAMES), smooth=model["smooth"],
         **{f"{part}_{key}": a for part in ("det", "cls") for key, a in zip(KEYS, model[part])})
    t_fit = time.time() - t0
    log(f"phase {k}: fitted in {t_fit:.0f} s, peak {peak_gb():.1f} GB, trees equal to the stored model's: {same}")
    res = score_all(model, workers)
    rep = report(res) | {"phase": k, "same_as_stored": same, "fit_seconds": t_fit, "peak_gb": peak_gb(),
                         "seconds": time.time() - t0}
    write_result(OUT / f"phase_{k}.npz", res, rep)
    log(f"phase {k}: done in {rep['seconds']:.0f} s, peak {rep['peak_gb']:.1f} GB, taus {rep['taus']}")


# ---------------------------------------------------------------- summary

def bootstrap(rep: dict) -> dict[str, dict[str, tuple[float, float]]]:
    """95 % interval per case of the stored model's val numbers: clean and damaged scans resampled separately."""
    val = {}
    labels = official("val", 1)[1]
    with np.load(OUT / "stored.npz") as a:
        assert [lab["scan_id"] for lab in labels] == list(a["val_ids"])
        val = {"p": a["val_p"], "final": a["val_final"], "labels": labels}
    clean = np.array([lab["degradation_class"] == 0 for lab in labels])
    i0, i1 = np.flatnonzero(clean), np.flatnonzero(~clean)
    rng = np.random.default_rng(0)
    got = {c: [] for c in CASES}
    for _ in range(N_BOOT):
        pick = np.r_[rng.choice(i0, i0.size), rng.choice(i1, i1.size)]
        for c in CASES:  # practice convention: tau is part of the result, so it is redrawn too
            tau = practice_tau(val["p"][pick[:i0.size], -1]) if c == "practice" else rep["taus"][c]
            got[c].append(numbers(val, tau, pick))
    return {c: {m: tuple(np.percentile([g[m] for g in got[c]], (2.5, 97.5))) for m in got[c][0]} for c in CASES}


def summary() -> None:
    """Write summary.md from stored.npz and the finished phases."""
    st = read_report(OUT / "stored.npz")
    phases = {k: read_report(OUT / f"phase_{k}.npz") for k in range(6) if (OUT / f"phase_{k}.npz").exists()}
    boot = bootstrap(st)
    names = {"far": "FAR", "missed": "missed", "premature": "premature", "lat_med": "latency median",
             "lat_mean": "latency mean", "f1": "macro-F1"}
    fmt = {"far": ".2f", "missed": ".1f", "premature": ".1f", "lat_med": ".1f", "lat_mean": ".1f", "f1": ".3f"}
    out = ["# Track A: refit noise and bootstrap intervals (n1)", "",
           f"Written {time.strftime('%Y-%m-%d %H:%M')} by `results/track_a/n1_refit_ci.py`. Refits finished: "
           f"{', '.join(map(str, phases)) or 'none'} of 0-5 (phase 0 = the stored model's rows).", "",
           "Refit columns: levels and numbers chosen and measured anew per refit. Bootstrap: 95 % interval over the "
           f"val scans ({N_BOOT} draws, clean and damaged resampled separately), stored model, fixed level (practice "
           "convention: level redrawn). It covers the choice of val scans, not refit noise.", ""]
    for c in CASES:
        out += [f"## {TITLE[c]}", "", "| Number | stored model | refit mean | refit min-max | bootstrap 95 % |",
                "|---|---|---|---|---|"]
        rows = [("tau", st["taus"][c], [p["taus"][c] for p in phases.values()], ".4f", None)]
        rows += [(f"val {names[m]}", st["val"][c][m], [p["val"][c][m] for p in phases.values()], fmt[m], boot[c][m])
                 for m in names]
        if c != "practice":
            rows += [(f"{t} {names[m]}", st[t][c][m], [p[t][c][m] for p in phases.values()], fmt[m], None)
                     for t in train.TUNE_LISTS for m in ("far", "missed", "premature", "lat_med")]
        for name, s, r, f, b in rows:
            mean, span = (f"{np.mean(r):{f}}", f"{min(r):{f}} to {max(r):{f}}") if r else ("-", "-")
            ci = f"{b[0]:{f}} to {b[1]:{f}}" if b else "-"
            out.append(f"| {name} | {s:{f}} | {mean} | {span} | {ci} |")
        out.append("")
    out += ["## Refits", "", "| Phase | det = stored | cls = stored | tau case 1 (exact) | tau case 2 (exact) | "
            "minutes | peak GB |", "|---|---|---|---|---|---|---|"]
    for k, p in phases.items():
        t = p["taus"]
        out.append(f"| {k} | {p['same_as_stored']['det']} | {p['same_as_stored']['cls']} | {t['case1']:.3f} "
                   f"({t['case1_exact']:.5f}) | {t['case2']:.3f} ({t['case2_exact']:.5f}) | {p['seconds'] / 60:.1f} | "
                   f"{p['peak_gb']:.1f} |")
    (OUT / "summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    log(f"wrote {OUT / 'summary.md'} from {len(phases)} refits")


def main() -> int:
    """Run the missing phases within the time budget, then the summary; 1 if a phase failed."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--phases", type=int, nargs="+", default=list(range(6)), choices=range(6))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--summary", action="store_true", help="only rewrite summary.md")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    start, failed = time.time(), 0
    if not args.summary:
        log(f"job start: phases {args.phases}, budget {args.hours} h, {args.workers} workers")
        if not (OUT / "stored.npz").exists():
            run_stored(args.workers)
        done = sorted((p for p in OUT.glob("phase_[0-5].npz")), key=lambda p: p.stat().st_mtime)
        last = read_report(done[-1])["seconds"] if done else None
        for k in args.phases:
            if (OUT / f"phase_{k}.npz").exists():
                log(f"phase {k}: exists, skipped")
                continue
            used = time.time() - start
            if used + 1.15 * (last or 0) > args.hours * 3600:
                log(f"stop before phase {k}: {used / 3600:.2f} h used, a phase takes about {last / 60:.0f} min")
                break
            try:
                t0 = time.time()
                run_phase(k, args.workers)
                last = time.time() - t0
            except Exception:  # unattended: keep the other phases
                failed += 1
                log(f"phase {k}: FAILED\n{traceback.format_exc()}")
    summary()
    log(f"job end after {(time.time() - start) / 3600:.2f} h, {failed} failed")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())

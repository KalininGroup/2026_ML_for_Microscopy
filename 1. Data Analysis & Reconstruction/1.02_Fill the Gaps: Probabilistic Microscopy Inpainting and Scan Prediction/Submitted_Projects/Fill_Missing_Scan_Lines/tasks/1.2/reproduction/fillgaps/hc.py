"""Harness shared by the Hillclimb problems (hillclimb/problems/*): run the candidate, store what it
returned, and score it with the organizer evaluator.  The split (visible = dev acquisitions,
holdout = held-out acquisitions) comes from HILLCLIMB_SPLIT."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import data, masks, metrics, replay as RP, uncertainty as U

ROOT = Path(__file__).resolve().parents[1]
REPLAY_FRACTIONS = [0.125, 0.25, 0.5]
LATCH = ROOT / "hillclimb" / "HOLDOUT_UNLOCKED"


def split():
    s = os.environ.get("HILLCLIMB_SPLIT", "validation")
    if s == "holdout":
        from . import freeze
        freeze.check()                      # frozen, and unchanged since the freeze
        return "heldout"
    return "dev"


def _mean_finite(v):
    v = np.asarray(v, float)
    f = v[np.isfinite(v)]
    return float(f.mean()) if f.size else float("inf")


# ----------------------------------------------------------------------------
# replay problem
# ----------------------------------------------------------------------------

def _workers():
    return max(1, int(os.environ.get("HC_WORKERS", min(8, os.cpu_count() or 1))))


def _pmap(fn, jobs):
    """Fork pool (the candidate module is inherited by the children); results in job order."""
    w = min(_workers(), len(jobs))
    if w <= 1:
        return [fn(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(w) as pool:
        return pool.map(fn, jobs, chunksize=1)


_CTX = {}


def _replay_job(job):
    seq, frac = job
    solution, out = _CTX["solution"], _CTX["out"]
    recs = data.sequences(split())[seq]
    frames = [data.load(r["name"]) for r in recs]
    names = [r["name"] for r in recs]
    res = RP.replay(frames, names, solution.make_policy(), solution.make_reconstructor(), frac, keep=True)
    key = f"{seq.replace('/', '_')}@{frac:g}"
    H = frames[0].shape[0]
    rowmask = np.zeros((len(res), H), bool)
    for i, r in enumerate(res):
        rowmask[i, r["_rows"]] = True
    np.savez_compressed(out / f"{key}.npz", rowmask=rowmask,
                        recon=np.stack([r["_recon"] for r in res]).astype(np.float32),
                        std=np.stack([r["_std"] for r in res]).astype(np.float32))
    return dict(key=key, sequence=seq, fraction=frac, frames=names)


def replay_run(solution, outdir="output", fractions=None):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    _CTX.update(solution=solution, out=out)
    jobs = [(seq, frac) for seq in data.sequences(split()) for frac in (fractions or REPLAY_FRACTIONS)]
    (out / "index.json").write_text(json.dumps(_pmap(_replay_job, jobs)))


def replay_score(outdir="output"):
    """Organizer metrics on the unscanned pixels of every frame.  Hard checks: exactly the budgeted
    number of distinct rows per frame, scanned rows returned bit-identically."""
    out = Path(outdir)
    index = json.loads((out / "index.json").read_text())
    want = {(s, f) for s in data.sequences(split()) for f in REPLAY_FRACTIONS}
    assert {(i["sequence"], i["fraction"]) for i in index} == want, "missing or extra replay instances"
    cals = U.load(ROOT / "models" / "calibration.json") if (ROOT / "models" / "calibration.json").exists() else {}
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    cal = cals.get(f"replay:{meta.get('recon')}:{meta.get('schedule') or 'fixed'}")
    rows, inst = [], {}
    for it in index:
        z = np.load(out / f"{it['key']}.npz")
        recs = data.sequences(split())[it["sequence"]]
        assert [r["name"] for r in recs] == it["frames"]
        ps = []
        for t, r in enumerate(recs):
            raw = data.read_raw(r["name"])
            g = data.gray(raw)
            H = g.shape[0]
            k = max(2, int(round(it["fraction"] * H)))
            rm = z["rowmask"][t]
            assert rm.sum() == k, f"{it['key']} frame {t}: {rm.sum()} rows scanned, budget {k}"
            mask = np.repeat(~rm[:, None], g.shape[1], 1)
            rec = z["recon"][t].astype(np.float64)
            std = U.floor_std(z["std"][t].astype(np.float64), np.where(mask, 0.0, rec), mask)
            s = metrics.score(raw, rec, mask, cal.apply(std, mask) if cal is not None else std)
            assert s["changed_observed"] == 0, f"{it['key']} frame {t}: measured pixels changed"
            rows.append(dict(sequence=it["sequence"], fraction=it["fraction"], t=t, frame=r["name"], rows_measured=int(k), rows_total=H, **s))
            ps.append(s["PSNR"])
        inst[it["key"]] = _mean_finite(ps)
    return dict(score=float(np.mean(list(inst.values()))), instances=inst), rows


# ----------------------------------------------------------------------------
# static problem
# ----------------------------------------------------------------------------

def _static_job(job):
    i, name = job
    solution, out = _CTX["solution"], _CTX["out"]
    g = data.load(name)
    pack, index = {}, []
    for mid in masks.SUITE:
        m = masks.make(mid, name, g.shape)
        if not m.any() or m.all():
            continue
        rec, std = solution.reconstruct(np.where(m, np.nan, g), m)
        rec = np.asarray(rec, np.float64)
        # harness check on the candidate's full output, before only the missing pixels are stored
        changed = int(np.count_nonzero(rec[~m] != g[~m]))
        pack[f"{mid}/recon"] = rec[m].astype(np.float32)
        pack[f"{mid}/std"] = np.asarray(std, np.float64)[m].astype(np.float32)
        index.append(dict(file=f"{i:04d}.npz", image=name, mask=mid, changed_observed=changed,
                          finite=bool(np.isfinite(rec).all())))
    np.savez_compressed(out / f"{i:04d}.npz", **pack)
    return index


def static_run(solution, outdir="output"):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    _CTX.update(solution=solution, out=out)
    jobs = [(i, r["name"]) for i, r in enumerate(data.images(split()))]
    index = [it for part in _pmap(_static_job, jobs) for it in part]
    (out / "index.json").write_text(json.dumps(index))


def static_score(outdir="output"):
    out = Path(outdir)
    index = json.loads((out / "index.json").read_text())
    want = set()
    recs = {r["name"]: r for r in data.images(split())}
    for n in recs:
        shp = data.load(n).shape
        for mid in masks.SUITE:
            m = masks.make(mid, n, shp)
            if m.any() and not m.all():
                want.add((n, mid))
    assert {(i["image"], i["mask"]) for i in index} == want, "missing or extra (image, mask) cases"
    rows, cache = [], {}
    for it in index:
        assert it["changed_observed"] == 0 and it["finite"], f"{it['image']} {it['mask']}: measured pixels changed or non-finite output"
        if it["file"] not in cache:
            cache = {it["file"]: np.load(out / it["file"])}
        z = cache[it["file"]]
        raw = data.read_raw(it["image"])
        g = data.gray(raw)
        m = masks.make(it["mask"], it["image"], g.shape)
        rec, std = g.copy(), np.zeros_like(g)
        rec[m] = z[f"{it['mask']}/recon"].astype(np.float64)
        std[m] = z[f"{it['mask']}/std"].astype(np.float64)
        s = metrics.score(raw, rec, m, std)
        rows.append(dict(image=it["image"], group=recs[it["image"]]["group"], mask=it["mask"], mask_family=masks.FAMILY[it["mask"]],
                         mask_seed=masks.cli_seed(Path(it["image"]).stem, masks.SUITE[it["mask"]][0]), **s))
    inst = {mid: _mean_finite([r["PSNR"] for r in rows if r["mask"] == mid]) for mid in masks.SUITE}
    return dict(score=float(np.mean(list(inst.values()))), instances=inst), rows


def write_result(result, rows, name):
    """Score for Hillclimb plus the per-case table next to it (and a copy under runs/hillclimb/ when writable)."""
    import csv
    res_path = Path(os.environ.get("HILLCLIMB_RESULT", "result.json"))
    res_path.write_text(json.dumps(result))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    for target in (res_path.with_name(f"{name}_cases.csv"),):
        with open(target, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return res_path.with_name(f"{name}_cases.csv")

"""Real-data consistency analysis of saved candidate-region masks (no ground truth exists; nothing here is accuracy).
  fb_repeatability   boundary IoU - chance between Forward and Backward masks (each from its own scan); unfused variants only
  cross_acquisition  SDM vs PFM boundary IoU - chance after integer registration (non-wrapped overlap); all variants incl. fused
  size_w1_nm         Wasserstein-1 between Forward and Backward equivalent-diameter distributions (unfused)
Uncertainty: 5000 position-level bootstrap resamples stratified by material (seed 20261217); cross-acquisition statistics redraw the
registration shift in every replicate (Forward or Backward estimate, then integer jitter in [-1, 1] on both axes).
Usage: python scripts/analyze_real_segmentation.py VARIANT[,VARIANT...] [--base S0] [--channel-base VARIANT]"""
import argparse, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import crossfit as CF  # noqa: E402
from src.label_free import metrics as M  # noqa: E402

SEG = ROOT / "results" / "phase5" / "real_seg"
CROSS = pd.read_csv(ROOT / "docs" / "phase4_diagnostics_r2" / "p4_cross_acquisition_registration.csv")
JIT = list(itertools.product((-1, 0, 1), repeat=2))
FIELDS = [(m, p) for m in CF.MATERIALS for p in CF.POSITIONS]


def tag(m, p, mod):
    return f"{m}_{p.replace(' ', '')}_{mod}"


def mask(v, m, p, mod, d):
    f = SEG / v / f"{tag(m, p, mod)}_{d}.npy"
    return np.load(f) if f.exists() else None


def cross_value(a, b, sh):
    sy, sx = sh
    bb = np.roll(b, (sy, sx), axis=(0, 1))
    ys = slice(12 + max(sy, 0), 256 - 12 + min(sy, 0)); xs = slice(12 + max(sx, 0), 256 - 12 + min(sx, 0))
    return M.iou_minus_chance(M.boundaries(a)[ys, xs], M.boundaries(bb)[ys, xs])[0]


def shift_candidates(m, p):
    r = CROSS[(CROSS.material == m) & (CROSS.position == p)].iloc[0]
    point = (int(round(r.shift_mean_dy)), int(round(r.shift_mean_dx)))
    cands = []
    for src in ("forward", "backward"):
        base = (int(round(r[f"shift_{src}_dy"])), int(round(r[f"shift_{src}_dx"])))
        cands += [(base[0] + j[0], base[1] + j[1]) for j in JIT]
    return point, cands


def field_metrics(v):
    rows = []
    for m, p in FIELDS:
        dirs = [d for d in ("Forward", "Backward") if mask(v, m, p, "SDM", d) is not None] or ["fused"]
        rec = dict(variant=v, material=m, position=p, fused=dirs == ["fused"])
        fb, w1, nreg, md = [], [], [], []
        for mod in ("SDM", "PFM"):
            ms = {d: mask(v, m, p, mod, d) for d in dirs}
            for d in dirs:
                nreg.append(len(M.region_areas(ms[d]))); dd = M.eq_diam_nm(ms[d]); md.append(np.median(dd) if len(dd) else np.nan)
            if dirs == ["Forward", "Backward"]:
                fb.append(M.iou_minus_chance(M.boundaries(ms["Forward"]), M.boundaries(ms["Backward"]))[0])
                w1.append(M.size_w1(ms["Forward"], ms["Backward"]))
        point, cands = shift_candidates(m, p)
        cv = {}
        for sh in [point] + cands:
            if sh in cv:
                continue
            cv[sh] = float(np.mean([cross_value(mask(v, m, p, "SDM", d), mask(v, m, p, "PFM", d), sh) for d in dirs]))
        rec.update(fb_repeatability=np.mean(fb) if fb else np.nan, size_w1_nm=np.mean(w1) if w1 else np.nan,
                   regions_per_image=np.mean(nreg), median_diam_nm=np.nanmean(md), cross_acquisition=cv[point],
                   cross_candidates=[cv[s] for s in cands])
        rows.append(rec)
    return rows


def bootstrap(rows_by_v, base, n=5000, seed=20261217):
    rng = np.random.default_rng(seed)
    idx = {mat: [i for i, (m, p) in enumerate(FIELDS) if m == mat] for mat in CF.MATERIALS}
    out = {v: {"fb": [], "cross": [], "d_fb": [], "d_cross": []} for v in rows_by_v}
    for _ in range(n):
        sel = np.concatenate([rng.choice(idx[mat], 3, replace=True) for mat in CF.MATERIALS])
        cpick = rng.integers(0, 18, size=len(sel))
        stats = {}
        for v, rows in rows_by_v.items():
            fb = np.array([rows[i]["fb_repeatability"] for i in sel], float)
            cr = np.array([rows[i]["cross_candidates"][c] for i, c in zip(sel, cpick)])
            stats[v] = (np.nanmean(fb) if not np.all(np.isnan(fb)) else np.nan, cr.mean())
        for v in rows_by_v:
            out[v]["fb"].append(stats[v][0]); out[v]["cross"].append(stats[v][1])
            out[v]["d_fb"].append(stats[v][0] - stats[base][0]); out[v]["d_cross"].append(stats[v][1] - stats[base][1])
    ci = lambda a: (np.nanpercentile(a, 2.5), np.nanpercentile(a, 97.5)) if not np.all(np.isnan(a)) else (np.nan, np.nan)
    return {v: {k: ci(np.array(x)) for k, x in d.items()} for v, d in out.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("variants"); ap.add_argument("--base", default="S0"); ap.add_argument("--out", default="summary_real")
    ap.add_argument("--channel-base")
    a = ap.parse_args()
    vs = a.variants.split(",")
    if a.base not in vs:
        vs = [a.base] + vs
    rows_by_v = {v: field_metrics(v) for v in vs}
    boot = bootstrap(rows_by_v, a.base)
    per_field = pd.DataFrame([{k: r[k] for k in r if k != "cross_candidates"} for v in vs for r in rows_by_v[v]])
    per_field.to_csv(SEG / f"{a.out}_per_field.csv", index=False)
    summ = []
    for v in vs:
        df = per_field[per_field.variant == v]
        b = boot[v]
        rec = dict(variant=v, fused=bool(df.fused.iloc[0]), fb_repeatability=df.fb_repeatability.mean(), fb_ci_lo=b["fb"][0], fb_ci_hi=b["fb"][1],
                   cross_acquisition=df.cross_acquisition.mean(), cross_ci_lo=b["cross"][0], cross_ci_hi=b["cross"][1],
                   d_cross_vs_base_lo=b["d_cross"][0], d_cross_vs_base_hi=b["d_cross"][1], d_fb_vs_base_lo=b["d_fb"][0], d_fb_vs_base_hi=b["d_fb"][1],
                   size_w1_nm=df.size_w1_nm.mean(), regions_per_image=df.regions_per_image.mean(), median_diam_nm=df.median_diam_nm.mean())
        for k in (1, 2, 3):
            pos = f"Position {k}"
            rec[f"fold{k}_cross"] = df[df.position == pos].cross_acquisition.mean()
            rec[f"fold{k}_fb"] = df[df.position == pos].fb_repeatability.mean()
        if a.channel_base and v != a.channel_base:
            vals = []
            for m, p in FIELDS:
                for mod in ("SDM", "PFM"):
                    for d in ("Forward", "Backward"):
                        x, y = mask(v, m, p, mod, d), mask(a.channel_base, m, p, mod, d)
                        if x is not None and y is not None:
                            vals.append(M.iou_minus_chance(M.boundaries(x), M.boundaries(y))[0])
            rec["channel_agreement_vs_topography"] = float(np.mean(vals)) if vals else np.nan
        summ.append(rec)
    s = pd.DataFrame(summ); s.to_csv(SEG / f"{a.out}.csv", index=False)
    pd.set_option("display.width", 250); print(s.round(4).to_string())


if __name__ == "__main__":
    main()

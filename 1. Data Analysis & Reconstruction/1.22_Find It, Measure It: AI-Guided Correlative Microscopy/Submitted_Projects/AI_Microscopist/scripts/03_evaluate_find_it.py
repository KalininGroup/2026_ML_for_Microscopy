"""Blind ROI-recovery evaluation on the Nb3Sn wire ("Find It").

Task: given only the 60 um survey layers (SE, 60 um AFM, EDS Cu/Nb/Sn/Ta) plus the 700 um overview, choose where to
place a ~20 um high-resolution AFM scan. Ground truth = the nested 20 um AFM frame that was actually acquired
(``afm20_topography``), located by registering it directly to SE (the stage frame is offset by ~19 um). It is hidden
from every method: blind mode strips the channels, their registration spec and every note that mentions them.

Methods (each yields one 20 um box):
  a) random      - uniformly random box inside the 60 um field (Monte-Carlo expectation, N=5000)
     grid        - best / mean of the 3x3 regular tiling (what a naive raster would hit)
  b) se_variance - window with maximum local high-pass SE variance (classic "most texture" heuristic)
  c) engine      - window maximising the summed priority of engine ROIs (correlative engine only, no LLM)
  d) agent       - Claude agent (blind run, opus): first high_res_afm recommendation, centred 20 um box

Metrics:
  IoU with GT box; centre distance (um); fraction of GT box covered;
  boundary-defect capture: fraction of all filament/matrix phase-boundary defect pixels in the field that fall in the
  box, and defect enrichment (defect density in box / field mean). Boundary = Otsu Nb-vs-Cu EDS phase edge (+/-0.5 um);
  defect = boundary pixel with |SE high-pass z| > 2.5 (voids, cracks, reaction-layer anomalies).

Usage:
  python scripts/03_evaluate_find_it.py                 # reuse latest blind agent run if present
  python scripts/03_evaluate_find_it.py --run-agent     # launch a fresh blind opus run first (costs API tokens)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import correlative_engine as ce  # noqa: E402
import agent_microscopist as am  # noqa: E402

OUT = ce.OUT_ROOT / "evaluation"
BOX = 20.0
rng = np.random.default_rng(0)


def box_at(cx, cy, fb, side=BOX):
    """Square box centred at (cx, cy), shifted to lie inside field bounds fb."""
    h = side / 2
    cx = min(max(cx, fb[0] + h), fb[1] - h)
    cy = min(max(cy, fb[2] + h), fb[3] - h)
    return [cx - h, cx + h, cy - h, cy + h]


def iou(a, b):
    ix = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
    inter = ix * iy
    ua = (a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - inter
    return inter / ua, inter / ((b[1] - b[0]) * (b[3] - b[2]))


def centre(b):
    return (b[0] + b[1]) / 2, (b[2] + b[3]) / 2


class Scorer:
    def __init__(self, fa: ce.FieldAnalysis, gt):
        from scipy import ndimage as ndi
        self.g, self.gt = fa.grid, gt
        g = self.g
        p = abs(g.px)
        nb, cu = fa.maps["eds_Nb"], fa.maps["eds_Cu"]
        r = ce.nan_gaussian(nb, 0.15 / p) - ce.nan_gaussian(cu, 0.15 / p)
        thr, _ = ce._otsu(r)
        phase = r > thr
        edge = phase ^ ndi.binary_erosion(phase, iterations=1)
        self.boundary = ndi.binary_dilation(edge, iterations=max(1, int(round(0.5 / p)))) & np.isfinite(r)
        sez = fa.maps["se_z"]
        self.defect = self.boundary & (np.abs(np.nan_to_num(sez)) > 2.5)
        self.valid = np.isfinite(r) & np.isfinite(sez)
        self.sevar = ce.nan_gaussian(np.nan_to_num(sez) ** 2, 1.0 / p)
        self.phase = phase
        self.total_def = max(int(self.defect.sum()), 1)
        self.field_density = self.defect.sum() / max(self.valid.sum(), 1)

    def mask(self, b):
        xs, ys = self.g.xs, self.g.ys
        return (xs[None, :] >= b[0]) & (xs[None, :] <= b[1]) & (ys[:, None] >= b[2]) & (ys[:, None] <= b[3])

    def score(self, b):
        m = self.mask(b)
        i, cov = iou(b, self.gt)
        cx, cy = centre(b)
        gx, gy = centre(self.gt)
        d = self.defect[m].sum()
        dens = d / max((m & self.valid).sum(), 1)
        return {"box_um": [round(v, 2) for v in b], "iou_gt": round(i, 4), "gt_covered": round(cov, 4),
                "centre_dist_um": round(float(np.hypot(cx - gx, cy - gy)), 2),
                "defect_capture": round(d / self.total_def, 4),
                "defect_enrichment": round(dens / max(self.field_density, 1e-12), 3),
                "boundary_fraction": round(float(self.boundary[m].mean()), 4)}


def sliding_best(score_map, g, fb, step_um=1.0):
    """Centre of the 20 um window maximising the mean of score_map."""
    best, bc = -np.inf, None
    for cx in np.arange(fb[0] + BOX / 2, fb[1] - BOX / 2 + 1e-6, step_um):
        for cy in np.arange(fb[2] + BOX / 2, fb[3] - BOX / 2 + 1e-6, step_um):
            xs, ys = g.xs, g.ys
            mx = (xs >= cx - BOX / 2) & (xs <= cx + BOX / 2)
            my = (ys >= cy - BOX / 2) & (ys <= cy + BOX / 2)
            v = np.nanmean(score_map[np.ix_(my, mx)])
            if v > best:
                best, bc = v, (cx, cy)
    return bc


def all_blind_runs():
    runs = sorted(am.RUNS_ROOT.glob("nb3sn_wire_*_blind*"), key=lambda p: p.stat().st_mtime)
    return [r for r in runs if (r / "plan.json").exists() and (r / "trace.json").exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-agent", action="store_true", help="launch new blind agent run(s) first (costs API tokens)")
    ap.add_argument("--repeats", type=int, default=1, help="number of independent blind agent runs with --run-agent")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--agent-run", action="append", default=None,
                    help="existing blind run directory (repeatable); default: every blind run on disk")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # ground truth from the unblinded loader (never shown to any method)
    full = ce.load_wire(ce.DATA_ROOT)["field_60um"]
    ce.register_field(full, verbose=True)
    a20 = full.channels["afm20_topography"]
    reg20 = full.registration["afm20"]
    if not reg20.get("accepted"):
        raise SystemExit("AFM20 registration rejected; ground truth would be nominal only")
    gt = list(a20.wframe.bounds)             # registered (image-matched) location of the hidden scan
    gt_nominal = list(a20.frame.bounds)      # stage-reported location, kept for reference

    # blind analysis shared by every method
    if a.run_agent:
        for k in range(a.repeats):
            am.run_sample("nb3sn_wire", a.model, "high", blind=True, tag=f"eval{k + 1}")
    run_dirs = [Path(p) for p in a.agent_run] if a.agent_run else all_blind_runs()
    sess = am.MicroscopistSession("nb3sn_wire", OUT / "_blind_engine", blind=True, verbose=True)
    fa = sess.fa()
    assert "afm20_topography" not in fa.field.channels, "blinding failed"
    se = fa.field.channels["se"]
    fb = list(se.wframe.bounds)
    S = Scorer(fa, gt)
    res = {"ground_truth_box_um": [round(v, 2) for v in gt],
           "ground_truth_nominal_box_um": [round(v, 2) for v in gt_nominal],
           "ground_truth_registration": {k: reg20.get(k) for k in ("dx_um", "dy_um", "scale", "peak_ncc", "peak_z",
                                                                    "peak_ratio", "sigma_um", "method")},
           "ground_truth_note": "registered location of the hidden 20 um AFM scan (AFM20 -> SE cross-correlation); "
                                "the stage-reported frame is offset by the registration shift",
           "field_bounds_um": [round(v, 2) for v in fb], "box_um": BOX,
           "field_defect_pixels": int(S.defect.sum()), "methods": {}}

    # a) random + grid
    rs = []
    for _ in range(5000):
        cx, cy = rng.uniform(fb[0] + BOX / 2, fb[1] - BOX / 2), rng.uniform(fb[2] + BOX / 2, fb[3] - BOX / 2)
        rs.append(S.score(box_at(cx, cy, fb)))
    keys = ("iou_gt", "gt_covered", "centre_dist_um", "defect_capture", "defect_enrichment", "boundary_fraction")
    res["methods"]["random (expectation, N=5000)"] = {k: round(float(np.mean([r[k] for r in rs])), 4) for k in keys} | \
        {"iou_gt_p95": round(float(np.percentile([r["iou_gt"] for r in rs], 95)), 4)}
    grid = []
    for i in range(3):
        for j in range(3):
            cx = fb[0] + BOX / 2 + i * (fb[1] - fb[0] - BOX) / 2
            cy = fb[2] + BOX / 2 + j * (fb[3] - fb[2] - BOX) / 2
            grid.append(S.score(box_at(cx, cy, fb)))
    res["methods"]["uniform 3x3 grid (mean tile)"] = {k: round(float(np.mean([r[k] for r in grid])), 4) for k in keys}

    # b) SE variance heuristic
    c = sliding_best(S.sevar, S.g, fb)
    res["methods"]["SE-variance heuristic"] = S.score(box_at(*c, fb))

    # c) engine only: summed ROI priority density
    pr = np.zeros(S.g.shape, np.float32)
    for r in fa.rois:
        if r.get("type") == "context region":
            continue
        rr, cc = S.g.world_to_pix(*r["centroid_um"])
        rr, cc = int(round(float(rr))), int(round(float(cc)))
        if 0 <= rr < pr.shape[0] and 0 <= cc < pr.shape[1]:
            pr[rr, cc] += r["priority"] or 0
    c = sliding_best(pr, S.g, fb)
    res["methods"]["correlative engine only (ROI priority)"] = S.score(box_at(*c, fb))

    # d) agent: every blind run on disk, flagged by leak status; aggregate over leak-free runs only
    agent_rows = []
    for rd_ in run_dirs:
        raw = (rd_ / "trace.json").read_text()
        tr = json.loads(raw)
        plan = json.loads((rd_ / "plan.json").read_text())
        leak = raw.lower().count("afm20")
        recs = [r for r in plan["recommendations"] if r["modality"] == "high_res_afm" and r.get("field") == "field_60um"]
        name = f"engine + Claude agent (blind) [{rd_.name.split('_blind')[0].replace('nb3sn_wire_', '')}" \
               f"{rd_.name.split('_blind')[1]}]"
        if not recs:
            res["methods"][name] = {"error": "no high_res_afm proposal in field_60um", "leak_mentions": leak}
            continue
        r0 = recs[0]
        sc = S.score(box_at(r0["x_um"], r0["y_um"], fb))
        sc.update({"agent_rank": r0["rank"], "agent_fov_um": r0["fov_um"], "agent_uncertainty": r0["uncertainty"],
                   "agent_run": str(rd_.relative_to(ROOT)), "model": tr.get("model"),
                   "cost_usd": tr.get("estimated_cost_usd"), "leak_mentions_afm20": leak, "leak_free": leak == 0,
                   "tool_sequence": tr.get("tool_sequence")})
        if 5 <= r0["fov_um"] <= 60:
            sc["native_fov_score"] = S.score(box_at(r0["x_um"], r0["y_um"], fb, r0["fov_um"]))
        res["methods"][name + ("" if leak == 0 else " (LEAKED: excluded)")] = sc
        if leak == 0:
            agent_rows.append(sc)
    if agent_rows:
        keys_a = ("iou_gt", "gt_covered", "centre_dist_um", "defect_capture", "defect_enrichment")
        res["agent_leak_free_summary"] = {"n_runs": len(agent_rows)} | {
            k: {"mean": round(float(np.mean([r[k] for r in agent_rows])), 4),
                "min": round(float(np.min([r[k] for r in agent_rows])), 4),
                "max": round(float(np.max([r[k] for r in agent_rows])), 4)} for k in keys_a}
        cs = [centre(r["box_um"]) for r in agent_rows]
        res["agent_leak_free_summary"]["box_centre_spread_um"] = round(float(np.sqrt(np.var(cs, 0).sum())), 2)
    else:
        res["agent_leak_free_summary"] = {"n_runs": 0, "note": "no leak-free blind runs; use --run-agent"}

    res["methods"]["(reference) hidden ground-truth box itself"] = S.score(gt)
    res["methods"]["(reference) stage-nominal box of the hidden scan"] = S.score(gt_nominal)
    # percentile of each method against the random-box distribution (higher = better than random)
    rd = {k: np.array([r[k] for r in rs]) for k in ("defect_capture", "boundary_fraction")}
    for k, m in res["methods"].items():
        if "box_um" in m:
            m["defect_capture_pctile_vs_random"] = round(float((rd["defect_capture"] < m["defect_capture"]).mean() * 100), 1)
    (OUT / "find_it_results.json").write_text(json.dumps(res, indent=1))
    # figure
    plt = ce._plt()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), layout="constrained")
    g = S.g
    a0 = ce.resample(se.data, se.wframe, g)
    lo, hi = ce._disp(a0)
    for ax, title in zip(axes, ("SE + candidate 20 um boxes", "phase-boundary defects (red) on Nb/Cu phase map")):
        if ax is axes[0]:
            ax.imshow(a0, extent=g.extent, cmap="gray", vmin=lo, vmax=hi)
        else:
            ax.imshow(S.phase.astype(float), extent=g.extent, cmap="Greys", alpha=0.6)
            yy, xx = np.nonzero(S.defect)
            ax.scatter(g.xs[xx], g.ys[yy], s=0.2, c="red")
        am._rect(ax, gt, "lime", lw=2.2, label="GT 20 um AFM (registered, hidden)", fs=7)
        am._rect(ax, gt_nominal, "lime", lw=1.0, ls=":", label="stage-nominal", fs=6)
        cols = {"SE-variance heuristic": "orange", "correlative engine only (ROI priority)": "#4aa3ff"}
        for k, col in cols.items():
            m = res["methods"].get(k, {})
            if "box_um" in m:
                am._rect(ax, m["box_um"], col, lw=1.8, ls="--", label=k.split(" (")[0], fs=7)
        for i, m in enumerate(agent_rows):
            am._rect(ax, m["box_um"], "magenta", lw=1.8, ls="--", label=f"agent run {i + 1}", fs=7)
        ax.set_xlim(fb[0], fb[1]); ax.set_ylim(fb[3], fb[2])
        ax.set_title(title, fontsize=9); ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)")
    fig.suptitle("Blind ROI recovery on Nb3Sn 60 um field", fontsize=11)
    fig.savefig(OUT / "find_it_boxes.png", dpi=110)
    plt.close(fig)
    # markdown table
    L = ["| method | IoU w/ GT | GT covered | centre dist (um) | defect capture | defect enrichment | capture pctile vs random |",
         "|---|---|---|---|---|---|---|"]
    for k, m in res["methods"].items():
        if "error" in m:
            L.append(f"| {k} | n/a | | | | | |")
            continue
        L.append(f"| {k} | {m['iou_gt']:.3f} | {m['gt_covered']:.3f} | {m['centre_dist_um']:.1f} | "
                 f"{m['defect_capture']:.3f} | {m['defect_enrichment']:.2f} | {m.get('defect_capture_pctile_vs_random', '-')} |")
    (OUT / "find_it_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

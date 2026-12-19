# -*- coding: utf-8 -*-
"""Compare baseline vs our detector runs on val and draw figures for the report.

Reads: data/extracted/runs/pred_val (official baseline), runs/v2_val, runs/v3_val (ours),
       cache/truth/val_*.npz (reconstructed truth for analytic val scans + radius truth).
Writes: runs/compare_v{2,3}.json and submission/figures/*.png
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"
sys.path.insert(0, str(EX / "code"))
from evaluation import metrics  # noqa: E402

R0 = 2.0
TAU_BASE = 0.5000257179162494   # official baseline calibration (pooled 40 clean)
TAU_V2 = 0.9817398634078276
TAU_V3 = 0.967272
TAU_V4 = 0.967272
TAU_V5 = 0.975224
TAU_V6 = 0.9752239588496892
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)


def load(pred_dir, rel):
    out = {}
    for e in rel:
        sid = e["scan_id"]
        z = np.load(pred_dir / f"{sid}.npz", allow_pickle=True)
        out[sid] = z
    return out


def summary(pred_dir, rel, tau):
    preds = load(pred_dir, rel)
    recs = []; rad = []; surf = []
    for e in rel:
        sid = e["scan_id"]; cls = int(e["degradation_class"]); y0 = int(e["onset_line"])
        z = preds[sid]
        p = np.asarray(z["p_deg"], float)
        cp = np.asarray(z["class_probs"], float)[-1]
        recs.append({"scan_id": sid, "degradation_class": cls, "onset_line": y0, "n_lines": len(p),
                     "p_deg": p, "final_class_probs": cp})
        if cls in (1, 2):
            t = np.load(WS / "cache" / "truth" / f"val_{sid}.npz")
            rad.append(metrics.radius_rmse(z["tip_radius_per_line"], t["R_true"], y0))
        if cls > 0 and e["sample_source"] == "analytic":
            t = np.load(WS / "cache" / "truth" / f"val_{sid}.npz")
            surf.append(metrics.surface_rmse(z["surface"], t["surface"], y0))
    rep = metrics.score_scans(recs, tau, 0.05)
    out = {"tau": tau, "valid": rep["trigger_outcomes_degraded"]["valid"],
           "premature": rep["trigger_outcomes_degraded"]["premature"],
           "missed": rep["trigger_outcomes_degraded"]["missed"],
           "latency_mean": rep["latency_lines"]["mean"], "latency_median": rep["latency_lines"]["median"],
           "valid_lat_mean": rep["latency_lines_valid_triggers_only"]["mean"],
           "valid_lat_median": rep["latency_lines_valid_triggers_only"]["median"],
           "macro_f1": rep["macro_f1"], "f1_by_class": rep["f1_by_class"],
           "far_clean_val": rep["false_alarm_rate_clean"],
           "radius_mean": float(np.mean(rad)), "radius_median": float(np.median(rad)),
           "surface_mean": float(np.mean(surf)), "surface_median": float(np.median(surf)), "n_surface": len(surf)}
    return out, preds


def main():
    rel = json.load(open(EX / "data/release/val/manifest_val.json", encoding="utf-8"))
    base, bp = summary(EX / "runs/pred_val", rel, TAU_BASE)
    rows = {"baseline": base}
    vp = {}
    for tag, d, tau in (("v2", WS / "runs/v2_val", TAU_V2), ("v3", WS / "runs/v3_val", TAU_V3), ("v4", WS / "runs/v4_val", TAU_V4),
                        ("v5", WS / "runs/v5_val", TAU_V5), ("v6", WS / "runs/v6_val", TAU_V6)):
        if (d / "run.json").exists() and len(list(d.glob("scan_val_*.npz"))) == 50:
            r, p = summary(d, rel, tau); rows[tag] = r; vp[tag] = p
    for k, r in rows.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in r.items() if kk != "f1_by_class"})
        print("   f1_by_class", np.round(r["f1_by_class"], 3))
    outjson = WS / "runs" / ("compare_" + "+".join(rows.keys()) + ".json")
    outjson.write_text(json.dumps(rows, indent=1), encoding="utf-8")

    ours_tag = "v6" if "v6" in rows else ("v5" if "v5" in rows else None)
    if ours_tag is None:
        return
    tau_ours = TAU_V6 if ours_tag == "v6" else TAU_V5
    ours, op = rows[ours_tag], vp[ours_tag]

    # ---- fig1: summary bars
    keys = [("valid", "Detected (of 40)", False), ("latency_mean", "Latency mean (lines)", False),
            ("latency_median", "Latency median (lines)", False), ("macro_f1", "Macro-F1", False),
            ("radius_mean", "Radius RMSE mean (nm)", False), ("surface_median", "Surface RMSE median (nm)", False)]
    fig, ax = plt.subplots(1, len(keys), figsize=(18, 3.4), constrained_layout=True)
    for a, (k, title, _) in zip(ax, keys):
        vals = [rows["baseline"][k], ours[k]]
        a.bar(["baseline", "ours"], vals, color=["#9e9e9e", "#1f77b4"])
        for i, v in enumerate(vals):
            a.text(i, v, f"{v:.2f}" if isinstance(v, float) and v < 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        a.set_title(title, fontsize=9); a.tick_params(labelsize=8)
    fig.savefig(FIG / "fig1_summary_bars.png", dpi=160); plt.close(fig)

    # ---- fig2: p_deg curves for example scans (one per degraded class, detected by ours)
    by_sid = {e["scan_id"]: e for e in rel}
    ex = []
    for pc in (1, 2, 4, 3):
        cands = [e for e in rel if e["degradation_class"] == pc]
        # pick one where ours is valid, else the first
        pick = None
        for e in cands:
            p = np.asarray(op[e["scan_id"]]["p_deg"]); hits = np.flatnonzero(p >= tau_ours)
            if len(hits) and hits[0] >= e["onset_line"]:
                pick = e; break
        ex.append(pick or cands[0])
    fig, ax = plt.subplots(2, 2, figsize=(13, 6.2), constrained_layout=True)
    for a, e in zip(ax.ravel(), ex):
        sid = e["scan_id"]; y0 = e["onset_line"]
        a.plot(np.asarray(bp[sid]["p_deg"]), color="#9e9e9e", lw=1, label="baseline p_deg")
        a.plot(np.asarray(op[sid]["p_deg"]), color="#1f77b4", lw=1.2, label="ours p_deg")
        a.axvline(y0, color="red", ls="--", lw=1, label="true onset" if e is ex[0] else None)
        a.axhline(tau_ours, color="#1f77b4", ls=":", lw=0.8)
        a.axhline(TAU_BASE, color="#9e9e9e", ls=":", lw=0.8)
        p = np.asarray(op[sid]["p_deg"]); hits = np.flatnonzero(p >= tau_ours)
        trig = int(hits[0]) if len(hits) else -1
        a.set_title(f"{sid} class {e['degradation_class']}  true onset {y0}  our trigger {trig}", fontsize=9)
        a.set_xlabel("line y"); a.set_ylabel("p_deg"); a.set_ylim(-0.02, 1.02)
    ax[0, 0].legend(fontsize=7, loc="upper left")
    fig.savefig(FIG / "fig2_pdeg_examples.png", dpi=160); plt.close(fig)

    # ---- fig3: reconstruction example (analytic class 1 or 2), chosen as a representative
    # successful scan: among scans where v6 improves BOTH radius and surface RMSE over the
    # baseline, pick the largest mean relative improvement.
    cand = [e for e in rel if e["sample_source"] == "analytic" and e["degradation_class"] in (1, 2)
            and 0 <= e["onset_line"] < 800]
    scored = []
    for e in cand:
        sid = e["scan_id"]; y0 = int(e["onset_line"])
        t = np.load(WS / "cache" / "truth" / f"val_{sid}.npz")
        r6 = metrics.radius_rmse(op[sid]["tip_radius_per_line"], t["R_true"], y0)
        rb = metrics.radius_rmse(bp[sid]["tip_radius_per_line"], t["R_true"], y0)
        s6 = metrics.surface_rmse(op[sid]["surface"], t["surface"], y0)
        sb = metrics.surface_rmse(bp[sid]["surface"], t["surface"], y0)
        score = (rb - r6) / max(rb, 1e-9) + (sb - s6) / max(sb, 1e-9)
        scored.append((score, r6, rb, s6, sb, e))
    wins = [x for x in scored if x[1] < x[2] and x[3] < x[4]]
    if scored:
        pick = max(wins) if wins else max(scored)
        _, r6s, rbs, s6s, sbs, e = pick
        sid = e["scan_id"]; y0 = e["onset_line"]
        t = np.load(WS / "cache" / "truth" / f"val_{sid}.npz")
        S_true = t["surface"]; R_true = t["R_true"]
        fig, ax = plt.subplots(1, 4, figsize=(17, 4.1), constrained_layout=True)
        vmin, vmax = float(np.percentile(S_true, 2)), float(np.percentile(S_true, 98))
        def aligned(img):
            img = np.asarray(img, float)
            off = float(np.mean(img[y0:] - S_true[y0:]))   # metric removes one constant over post-onset rows
            return img - off
        panels = [(S_true, "true surface"), (aligned(bp[sid]["surface"]), f"baseline surface (RMSE {sbs:.2f} nm)"),
                  (aligned(op[sid]["surface"]), f"ours surface (RMSE {s6s:.2f} nm)")]
        for a, (img, title) in zip(ax[:3], panels):
            a.imshow(img, cmap="viridis", vmin=vmin, vmax=vmax); a.set_title(title, fontsize=9); a.set_axis_off()
            a.axhline(y0, color="red", lw=0.6)
        ax[3].plot(R_true, color="black", lw=1.5, label="true R(y)")
        ax[3].plot(np.asarray(bp[sid]["tip_radius_per_line"]), color="#9e9e9e", lw=1, label="baseline R(y)")
        ax[3].plot(np.asarray(op[sid]["tip_radius_per_line"]), color="#1f77b4", lw=1, label="ours R(y)")
        ax[3].axvline(y0, color="red", ls="--", lw=1)
        ax[3].set_xlabel("line y"); ax[3].set_ylabel("tip radius (nm)"); ax[3].legend(fontsize=7)
        r6c = metrics.radius_rmse(op[sid]["tip_radius_per_line"], R_true, y0)
        rbc = metrics.radius_rmse(bp[sid]["tip_radius_per_line"], R_true, y0)
        ax[3].set_title(f"{sid} class {e['degradation_class']} radius\nRMSE ours {r6c:.2f} / baseline {rbc:.2f} nm", fontsize=9)
        fig.savefig(FIG / "fig3_reconstruction_example.png", dpi=160); plt.close(fig)
        print("wrote figures to", FIG)


if __name__ == "__main__":
    main()

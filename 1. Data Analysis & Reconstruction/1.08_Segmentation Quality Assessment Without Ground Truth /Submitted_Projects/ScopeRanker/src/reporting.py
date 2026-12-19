"""CSV / JSON / PDF outputs and reproducibility info."""
from __future__ import annotations
import hashlib, json, platform, datetime
from pathlib import Path
import numpy as np
import pandas as pd


def ranking_csv(scores: pd.DataFrame) -> pd.DataFrame:
    """Challenge format: single 'file' column; rows ordered best->worst within each ROI."""
    s = scores.sort_values(["roi_id", "composite"], ascending=[True, False], kind="stable")
    return s[["file"]].reset_index(drop=True)


def run_info(cfg, specs) -> dict:
    import scipy, sklearn, pandas, sys
    h = hashlib.sha256("|".join(sorted(str(p) for s in specs for p in s.pred_paths.values())).encode()).hexdigest()[:16]
    return {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "pandas": pandas.__version__, "n_rois": len(specs), "file_list_hash": h, "config": cfg}


def write_outputs(result, cfg, specs, out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sc = result["scores"]
    paths = {"ranking": out / "ranking.csv", "scores": out / "scores_detailed.csv",
             "priority": out / "review_priority.csv", "raw": out / "raw_metrics.csv", "info": out / "run_info.json"}
    ranking_csv(sc).to_csv(paths["ranking"], index=False)
    sc.to_csv(paths["scores"], index=False)
    result["priority"].to_csv(paths["priority"], index=False)
    result["raw"].to_csv(paths["raw"], index=False)
    paths["info"].write_text(json.dumps(run_info(cfg, specs), indent=2, default=str))
    return {k: str(v) for k, v in paths.items()}


def pdf_report(result, cfg, path, validation=None, synthetic=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    sc, pri = result["scores"], result["priority"]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.3, 11.7)); fig.suptitle("MicroScan AI - quality assessment report", fontsize=15)
        txt = [f"ROIs: {sc.roi_id.nunique()}   variants scored: {len(sc)}",
               "Scores are estimated quality indicators (0-100, 50 = dataset median), NOT probabilities of correctness.",
               "Agreement metrics are prediction-to-prediction agreement, not ground-truth accuracy."]
        if synthetic:
            txt.insert(0, "*** SYNTHETIC DATA - software test, not challenge results ***")
        fig.text(0.07, 0.9, "\n".join(txt), va="top", fontsize=9)
        ax = fig.add_axes([0.1, 0.45, 0.8, 0.3])
        ax.hist(sc["composite"].dropna(), bins=20, color="#3b6fb6"); ax.set_xlabel("composite quality indicator"); ax.set_ylabel("count")
        ax2 = fig.add_axes([0.1, 0.08, 0.8, 0.26]); top = pri.head(10)[::-1]
        ax2.barh(top["roi_id"], top["review_priority"], color="#c0504d"); ax2.set_xlabel("review priority (top 10 ROIs)")
        pdf.savefig(fig); plt.close(fig)
        if validation is not None:
            fig = plt.figure(figsize=(8.3, 11.7)); fig.text(0.05, 0.95, "Validation against permitted ground truth", fontsize=13, va="top")
            v = validation[["method", "spearman", "pairwise_acc", "regret"]].round(3)
            fig.text(0.05, 0.9, v.to_string(index=False), family="monospace", fontsize=6.5, va="top")
            pdf.savefig(fig); plt.close(fig)
    return str(path)

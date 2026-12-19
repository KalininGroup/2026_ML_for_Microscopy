"""09 · One report with every extension result (stress tests + U-Net arm), next to the main results.

    python ours/09_extras_report.py > outputs/ours/extras_report.txt
"""

import json
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
O = Path("outputs/ours")


def show(title, path, cols=None, index_col=0):
    print(f"\n=== {title} ===  ({path})")
    if not Path(path).exists():
        print("  (not produced)")
        return None
    d = pd.read_csv(path, index_col=index_col)
    if cols:
        d = d[[c for c in cols if c in d.columns]]
    print(d.round(4).to_string())
    return d


log = O / "unet" / "train_log.json"
if log.exists():
    L = pd.DataFrame(json.loads(log.read_text()))
    best = L.loc[L.val_loss.idxmin()]
    print(f"U-Net: {len(L)} epochs, best held-out loss {best.val_loss:.5f} at epoch {int(best.epoch)}, "
          f"{L.minutes.iloc[-1]:.1f} min of training")
else:
    print("U-Net: not trained")

cols = ["f1", "f1_ci", "mean_err", "mean_err_ci", "fail_rate", "acc_fail_25", "acc_fail_50", "acc_fail_50_ci", "yield_75"]
show("Synthetic test: main methods", O / "final-ladder-test" / "summary.csv", cols)
show("Synthetic test: U-Net arm", O / "final-ladder-test-unet" / "summary.csv", cols)
show("Synthetic test: U-Net arm, paired vs official raw", O / "final-ladder-test-unet" / "paired_vs_official_raw.csv")
pn = O / "final-ladder-test-unet" / "per_noise.csv"
if pn.exists():
    p = pd.read_csv(pn, header=[0, 1], index_col=0)
    print("\n=== Synthetic test, U-Net arm: F1 per noise level ===")
    print(p["f1"].round(3).to_string())
    print("\n=== Synthetic test, U-Net arm: mean error (px) per noise level ===")
    print(p["mean_err"].round(3).to_string())
ecols = ["f1", "f1_ci", "mean_err", "mean_err_ci", "fail_rate"]
show("Experimental: main methods", O / "final-experimental" / "summary.csv", ecols)
show("Experimental: U-Net arm", O / "final-experimental-unet" / "summary.csv", ecols)
ch = O / "analysis-06-unet" / "enhancement_changes.csv"
if ch.exists():
    c = pd.read_csv(ch)
    print("\n=== Experimental: what the U-Net changes vs raw (sum over images) ===")
    print(c.groupby("enhancer")[["n_ref", "both", "lost_by_enh", "gained_by_enh", "missed_by_both"]].sum().to_string())
show("Experimental: are U-Net detections without raw support real?", O / "analysis-06-unet" / "support_precision.csv",
     index_col=None)
show("Column-level reliability, U-Net arm", O / "analysis-06-unet" / "column_reliability.csv", index_col=None)
for name in ["stress", "stress-classical"]:
    d = show(f"Stress tests ({name}), all noise levels", O / name / "stress_summary.csv")
    if d is not None:
        lv = pd.read_csv(O / name / "stress_per_level.csv", index_col=[0, 1])
        for col in ["vacuum_FP_per_10k_px", "vacancy_restored", "vacancy_restored_caught", "control_found"]:
            if col in lv:
                print(f"\n--- {col} by noise level ---")
                print(lv[col].unstack(0).round(3).to_string())
        break

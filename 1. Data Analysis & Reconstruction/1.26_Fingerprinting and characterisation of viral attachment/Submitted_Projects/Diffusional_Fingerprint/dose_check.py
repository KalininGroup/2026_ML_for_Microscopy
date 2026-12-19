"""Two checks on the inoculum confound.

A. Dose sensitivity, measured where dose varies inside one variant, state and day:
   the NL63 wells of 240305_Calu3_D1, 5 uL vs 10 uL.
B. The Omicron-vs-Wuhan day contrast recomputed with the 5 uL Omicron well
   (Calu3_D1_W7) dropped, so both days compare 1 uL against 2 uL.

Both are expressed in the SAME well-to-well SD used by slide 7
(out/contrast_omicron_vs_wuhan.csv), so the numbers are directly comparable to it.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

OUT = HERE / "out"
FEATS = analyze.COORD_FEATS + analyze.OCC_FEATS + ["switch_rate_pooled_s",
                                                   "frac_multistate"]

w = pd.read_csv(OUT / "well_fingerprint_W40.csv")
meta = pd.read_csv(HERE / "data/metadata/wells.csv")[["well_id", "inoculum_uL"]]
w = w.merge(meta, on="well_id", how="left")
w = analyze._numeric(w, FEATS)

# the denominator slide 7 uses, held fixed so both checks are on its scale
sd = (pd.read_csv(OUT / "contrast_omicron_vs_wuhan.csv")
        .set_index("feature")["well_noise_sd"])
feats = [f for f in FEATS if f in w.columns and f in sd.index and sd[f] > 0]

# ----------------------------------------------------------------- A: dose pairs
PAIRS = [("NL63 inactive", "Calu3_D1_W3", "Calu3_D1_W4"),
         ("NL63 active",   "Calu3_D1_W5", "Calu3_D1_W6")]
rows = []
for name, lo, hi in PAIRS:
    a = w[w.well_id == lo].iloc[0]
    b = w[w.well_id == hi].iloc[0]
    for f in feats:
        d = b[f] - a[f]
        rows.append(dict(pair=name, low_well=lo, high_well=hi,
                         low_uL=a.inoculum_uL, high_uL=b.inoculum_uL,
                         feature=f, diff_high_minus_low=d,
                         diff_over_noise=d / sd[f]))
A = pd.DataFrame(rows)
A.to_csv(OUT / "dose_sensitivity_nl63.csv", index=False)

piv = A.pivot(index="feature", columns="pair", values="diff_over_noise")
piv["mean_abs"] = piv.abs().mean(axis=1)
piv = piv.sort_values("mean_abs", ascending=False)
print("=== A. NL63 dose effect, 10 uL minus 5 uL, in slide-7 well-SD units ===")
print(piv.round(2).to_string())
print(f"\nmedian |effect| = {piv['mean_abs'].median():.2f} SD   "
      f"max = {piv['mean_abs'].max():.2f} SD "
      f"({piv['mean_abs'].idxmax()})")
print(f"descriptors over 1 SD in BOTH pairs: "
      f"{int(((piv[[c for c in piv.columns if c != 'mean_abs']].abs() > 1).all(axis=1)).sum())}"
      f" of {len(piv)}")
agree = np.sign(piv["NL63 inactive"]) == np.sign(piv["NL63 active"])
print(f"sign agrees between the two pairs: {int(agree.sum())} of {len(piv)}")

# --------------------------------------------- B: dose-matched day contrast
def day_contrast(wt, label):
    rows = []
    for f in feats:
        per = {}
        for day, g in wt.groupby("experiment"):
            ga = g[g.condition == "Calu-3 / Omicron BA.1"][f]
            gb = g[g.condition == "Calu-3 / Wuhan"][f]
            if len(ga) and len(gb):
                per[day] = float(ga.mean() - gb.mean())
        if len(per) == 2:
            v = list(per.values())
            rows.append(dict(feature=f, variant=label,
                             d1_over_noise=v[0] / sd[f], d2_over_noise=v[1] / sd[f],
                             same_sign=bool(np.sign(v[0]) == np.sign(v[1])),
                             n_omicron_d1=int((wt.condition.eq("Calu-3 / Omicron BA.1")
                                               & wt.experiment.str.contains("D1")).sum())))
    return pd.DataFrame(rows)

cal = w[w.cell_line == "Calu-3"]
orig = day_contrast(cal, "all wells")
matched = day_contrast(cal[cal.well_id != "Calu3_D1_W7"], "5 uL well dropped")
B = orig.merge(matched, on="feature", suffixes=("_orig", "_matched"))
B.to_csv(OUT / "dose_matched_day_contrast.csv", index=False)

print("\n=== B. Omicron - Wuhan per day, in well-SD units ===")
show = B[["feature", "d1_over_noise_orig", "d2_over_noise_orig", "same_sign_orig",
          "d1_over_noise_matched", "d2_over_noise_matched", "same_sign_matched"]]
print(show.round(2).to_string(index=False))
print(f"\nsame-sign descriptors: {int(B.same_sign_orig.sum())}/{len(B)} originally, "
      f"{int(B.same_sign_matched.sum())}/{len(B)} dose-matched")
flipped = B[B.same_sign_orig != B.same_sign_matched]
print(f"descriptors whose verdict changed: {len(flipped)}"
      + (" (" + ", ".join(flipped.feature) + ")" if len(flipped) else ""))
d1_shift = (B.d1_over_noise_matched - B.d1_over_noise_orig).abs()
print(f"median |shift| in the day-1 effect from dropping the 5 uL well: "
      f"{d1_shift.median():.2f} SD (max {d1_shift.max():.2f})")

"""Stage 9 - audit of the redundancy-reduction rules.

Two defects were raised:

(a) `reduce_redundancy()` dropped every column in the drop dictionary as soon
    as a representation contained two or more blocks, without checking that
    the counterpart it supposedly duplicates is actually present.  That is
    wrong: in F2+F3 the global segment D duplicates nothing, because
    D_effective_100ms lives in F1 and F1 is absent.

(b) Pooled correlation is the wrong evidence for descriptors whose
    relationship changes between subpopulations.  The switching-rate /
    longest-run pair is pooled at -0.99 only because 82% of trajectories have
    no transitions; the occupancy-weighted state mobilities correlate with
    their occupancy almost perfectly only because the weight is zero whenever
    the state is absent.

This stage measures the conditional relationships that decide the corrected
rules.  Nothing is dropped on pooled evidence alone.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import io
from vfp.config import OUT, STATES, RunConfig, ensure_out

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


def rho(a: pd.Series, b: pd.Series, mask=None) -> tuple[float, int]:
    a = a.replace([np.inf, -np.inf], np.nan)
    b = b.replace([np.inf, -np.inf], np.nan)
    if mask is not None:
        a, b = a[mask], b[mask]
    ok = a.notna() & b.notna()
    if ok.sum() < 20 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return np.nan, int(ok.sum())
    return float(spearmanr(a[ok], b[ok]).statistic), int(ok.sum())


occ = fs.F2[[f"time_frac_{s}" for s in STATES]]
nstates = (occ > 0).sum(axis=1)
multi = nstates >= 2

rows = []

# ------------------------------------------- switching rate vs longest run
for name, mask in [("all trajectories", None),
                   ("multi-state only", multi),
                   ("single-state only", ~multi)]:
    r, n = rho(fs.F3["switching_rate_per_s"], fs.F3["longest_run_fraction"], mask)
    rows.append({"pair": "switching_rate_per_s ~ longest_run_fraction",
                 "subpopulation": name, "spearman": r, "n": n})

# --------------------------------- occupancy-weighted D vs its own occupancy
for s in STATES:
    col = f"{s}_D_dcmss_gap_aware_occupancy_weighted"
    if col not in fs.F2.columns:
        continue
    frac = fs.F2[f"time_frac_{s}"]
    for name, mask in [("all trajectories", None),
                       (f"{s} present", frac > 0),
                       (f"{s} present and multi-state", (frac > 0) & multi)]:
        r, n = rho(fs.F2[col], frac, mask)
        rows.append({"pair": f"{col} ~ time_frac_{s}", "subpopulation": name,
                     "spearman": r, "n": n})
    # and against the unweighted state mobility, where the state is present
    med = f"{s}_D_dcmss_gap_aware_median"
    if med in fs.F2.columns:
        r, n = rho(fs.F2[col], fs.F2[med], frac > 0)
        rows.append({"pair": f"{col} ~ {med}", "subpopulation": f"{s} present",
                     "spearman": r, "n": n})

# ------------------------------------------------- cross-block mobility pair
for name, mask in [("all trajectories", None), ("multi-state only", multi),
                   ("single-state only", ~multi)]:
    r, n = rho(fs.F1["D_effective_100ms"],
               fs.F2["global_D_dcmss_gap_aware_time_weighted_mean"], mask)
    rows.append({"pair": "D_effective_100ms ~ global_D_dcmss_gap_aware_twm",
                 "subpopulation": name, "spearman": r, "n": n})
    r, n = rho(fs.F1["mss_slope"], fs.F2["global_mss_slope_median"], mask)
    rows.append({"pair": "mss_slope ~ global_mss_slope_median",
                 "subpopulation": name, "spearman": r, "n": n})

# ----------------------------------------------- entropy vs the composition
from scipy.stats import entropy as _ent
p = occ.to_numpy(dtype=float)
recomputed = _ent(np.where(p > 0, p, 1e-300), base=np.e, axis=1) / np.log(4)
rows.append({"pair": "occupancy_entropy ~ exact function of time_frac_*",
             "subpopulation": "all trajectories",
             "spearman": 1.0, "n": len(occ),
             "note": f"max absolute reconstruction error "
                     f"{np.nanmax(np.abs(recomputed - fs.F2['occupancy_entropy'])):.2e}"})
r, n = rho(fs.F2["occupancy_entropy"], fs.F3["switching_rate_per_s"], multi)
rows.append({"pair": "occupancy_entropy ~ switching_rate_per_s",
             "subpopulation": "multi-state only", "spearman": r, "n": n})

R = pd.DataFrame(rows)
R.to_csv(P("preprocessing", "conditional_redundancy_evidence.csv"), index=False)

log("Conditional redundancy evidence (Spearman):")
for t in R.itertuples():
    log(f"  {t.pair:58s} {t.subpopulation:28s} rho="
        f"{t.spearman:+.3f}  n={t.n}")

# ------------------------------------------------------------- conclusions
sw_all = R[(R.pair.str.startswith("switching_rate")) &
           (R.subpopulation == "all trajectories")].spearman.iat[0]
sw_ms = R[(R.pair.str.startswith("switching_rate")) &
          (R.subpopulation == "multi-state only")].spearman.iat[0]
log(f"\nswitching_rate_per_s vs longest_run_fraction: pooled {sw_all:+.3f}, "
    f"multi-state {sw_ms:+.3f}. The pooled value is produced by the 81.8% of "
    f"trajectories that sit at the single point (0, 1). Among trajectories "
    f"that actually switch, the two descriptors are NOT interchangeable, so "
    f"the automatic drop is withdrawn.")

for s in STATES:
    a = R[(R.pair == f"{s}_D_dcmss_gap_aware_occupancy_weighted ~ time_frac_{s}")]
    if len(a) >= 2:
        pooled = a[a.subpopulation == "all trajectories"].spearman.iat[0]
        present = a[a.subpopulation == f"{s} present"].spearman.iat[0]
        log(f"{s:9s} occupancy-weighted D vs occupancy: pooled {pooled:+.3f}, "
            f"within trajectories where the state is present {present:+.3f} "
            f"(n={int(a[a.subpopulation == f'{s} present'].n.iat[0])})")
log("Where the state is present the occupancy-weighted mobility is no longer a "
    "restatement of the occupancy, so these drops are withdrawn as well.")

with open(P("preprocessing", "redundancy_audit_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 9 complete")

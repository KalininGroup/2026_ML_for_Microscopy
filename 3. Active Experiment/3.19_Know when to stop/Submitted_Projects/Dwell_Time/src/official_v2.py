"""Round-2 official-format outputs for the 10 kV replay (Helios NanoLab, 12 regions, specimen held out)."""
import json, csv, numpy as np
from v3lib import dev_units
O = json.load(open("ctrl_official.json"))["official"]
U = {u["roi"]: u for u in dev_units()}
MAP = {"kws2_cheap_corrected": "cheap image (E1v), accept all", "kws2_accept_or_abstain": "controller: accept/abstain",
       "kws2_accept_dwell_abstain": "controller: + dwell"}
rows = []
for pol, key in MAP.items():
    for r in O[key]:
        u = U[r["roi"]]; low = u["cost"]["bse_low"] * 1e6 * 1024 * 1024; high = u["cost"]["bse_high"] * 1e6 * 1024 * 1024
        rows.append(dict(held_out_specimen=u["specimen"], specimen=u["specimen"], roi=u["src"], policy=pol,
                         prediction_fraction=r["est"] / 100, reference_fraction=r["ref"] / 100, error_pp=r["err"],
                         accepted=r["accepted"], cost_proxy=low + (high if "high dwell" in r["trace"] else 0), trace=r["trace"]))
with open("official/roi_results_round2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = {}
for pol in MAP:
    g = [r for r in rows if r["policy"] == pol]; specs = sorted({r["specimen"] for r in g}); acc = [r for r in g if r["accepted"]]
    per = [dict(specimen=s, mae_pp=float(np.mean([r["error_pp"] for r in g if r["specimen"] == s])),
                coverage=float(np.mean([r["accepted"] for r in g if r["specimen"] == s])),
                accepted_mae_pp=(float(np.mean([r["error_pp"] for r in acc if r["specimen"] == s])) if any(r["specimen"] == s for r in acc) else None)) for s in specs]
    summ[pol] = dict(n_rois=len(g), mae_pp_all=float(np.mean([p["mae_pp"] for p in per])),
                     accepted_mae_pp=float(np.mean([p["accepted_mae_pp"] for p in per if p["accepted_mae_pp"] is not None])),
                     coverage=len(acc) / len(g), correct_accept=sum(r["error_pp"] <= 5 for r in acc), wrong_accept=sum(r["error_pp"] > 5 for r in acc),
                     wrong_stop_fraction_of_accepted=sum(r["error_pp"] > 5 for r in acc) / len(acc),
                     wrong_stop_fraction_of_all=sum(r["error_pp"] > 5 for r in acc) / len(g),
                     justified_abstain=sum(r["error_pp"] > 5 for r in g if not r["accepted"]), unnecessary_abstain=sum(r["error_pp"] <= 5 for r in g if not r["accepted"]),
                     worst_specimen_mae_pp=max(p["mae_pp"] for p in per), cost_proxy=float(np.mean([r["cost_proxy"] for r in g])), per_specimen=per)
json.dump(dict(tolerance_pp=5.0, protocol="specimen held out; estimators and constants from the other two specimens (all instruments); acceptance constants fixed by tolerance and metallurgy",
               cost_units="dwell_microseconds_times_registered_crop_pixels; not actual time or dose",
               starter_reference={"training_mean": 14.26, "always_low_otsu": 15.67, "quality_gate_otsu": 15.09, "random_upgrade_otsu": 14.43}, policies=summ),
          open("official/summary_round2.json", "w"), indent=1)
for k, v in summ.items():
    print(f"{k:28s} MAE all {v['mae_pp_all']:5.2f} | accepted {v['accepted_mae_pp']:5.2f} | coverage {v['coverage']*100:3.0f}% | correct {v['correct_accept']} wrong {v['wrong_accept']} | cost {v['cost_proxy']/1e6:5.2f} M")

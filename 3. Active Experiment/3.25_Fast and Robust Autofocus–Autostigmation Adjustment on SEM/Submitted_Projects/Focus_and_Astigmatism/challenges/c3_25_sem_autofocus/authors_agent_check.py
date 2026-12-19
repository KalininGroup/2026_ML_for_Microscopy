"""Summary of the authors' agent (SEM-FASTGym, run_cv5.py, seed 0) from the kit's per-start files.
python authors_agent_check.py KIT/outputs/runs/cv5_plain47_64_64_32/seed0"""
import sys
import pandas as pd
d = pd.concat([pd.read_csv(f"{sys.argv[1]}/cv5_plain47_64_64_32_fold{f}/eval_val_final.csv") for f in range(5)])
print("starts", len(d)); print("outcomes", d.outcome.value_counts(normalize=True).round(4).to_dict())
print("mean images", round(d.steps.mean(), 2))
print("exact (outcome success)", round((d.outcome == "success").mean(), 4))
print("final point within one step, any outcome (includes runs that ran out of images)", round((d.final_distance <= 1).mean(), 4))
print("final point within one step, only runs that stopped (success or wrong stop)", round(((d.final_distance <= 1) & d.outcome.isin(["success", "wrong_stop"])).mean(), 4))

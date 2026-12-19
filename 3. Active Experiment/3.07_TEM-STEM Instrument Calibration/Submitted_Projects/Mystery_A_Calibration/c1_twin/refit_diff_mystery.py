"""Refit only the diffraction parameters of mystery-A with the robust coarse-scale stage; patch the profile if it changes."""
import sys, json; sys.path.insert(0, "c1_twin")
import synth, diff_fit
base = synth.base_profile(); m = synth.load_mystery()
est, f = diff_fit.fit_diff(m["diff"], base)
prof = json.load(open("c1_twin/mystery-A.profile.json"))
print("old", {k: round(prof[k], 4) for k in est}); print("new", {k: round(float(v), 4) for k, v in est.items()}, "cost", round(f, 3))
for k, v in est.items(): prof[k] = float(v)
json.dump(prof, open("c1_twin/mystery-A.profile.json", "w"), indent=1)

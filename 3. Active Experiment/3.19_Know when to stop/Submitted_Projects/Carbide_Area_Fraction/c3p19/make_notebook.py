"""Builds c3p19/3_19_know_when_to_stop.ipynb (executed afterwards with nbconvert)."""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 3.19 Know when to stop: carbide area fraction, reliability and acquisition decisions
Executable notebook for the 3.19 entry (HCCI SEM subset: 12 registered regions, 3 specimens, SE/BSE x low/high dwell).
It (1) reproduces the starter baselines, (2) trains a texture classifier on the **training specimens only**, (3) evaluates specimen-held-out
error vs cost vs coverage against the starter controls and 20-seed equal-budget random upgrades, (4) runs a **sequential decision trace through the starter's `Replay` API**
(the policy sees images only; labels are used afterwards to score), and (5) shows where it fails.
Cost is the starter's dwell x pixels proxy, not time or dose. Only 12 ROIs from 3 specimens: differences of ~1 pp are not significant.""")
code('''import os, sys, subprocess, json
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "c3p19" / "seg.py").is_file())
os.chdir(ROOT)
KIT = ROOT / "cache/s319_kit/michack3-reliable-sem-main"      # starter repo, unmodified (extracted from michack3-reliable-sem-main.zip)
DATA = KIT / "data/processed"
sys.path[:0] = [str(KIT / "src"), str(ROOT / "c3p19")]
os.environ["PYTHONPATH"] = str(KIT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
assert (DATA / "index.json").exists(), "prepare the data first: python scripts/download_data.py --archive '<HCCI Dataset .zip>' (see c3p19/NOTES.md)"
import numpy as np, matplotlib.pyplot as plt
from reliable_sem.core import Dataset, Replay
D = Dataset(DATA); print(len(D.regions), "ROIs;", sorted({r["specimen"] for r in D.regions}))''')
md("## 1. The data: four registered views per region and the common reference mask\nThe mask is shown for understanding only; it is never given to a policy.")
code('''views = ["bse_low", "bse_high", "se_low", "se_high"]
fig, ax = plt.subplots(3, 5, figsize=(15, 9))
for i, sp in enumerate(["AsCast", "Q980_0h_WC", "Q980_9h_AC"]):
    r = [x for x in D.regions if x["specimen"] == sp][0]
    for j, v in enumerate(views):
        ax[i, j].imshow(D.image(r["roi"], v), cmap="gray"); ax[i, j].set_title(f'{sp} {v} {r["views"][v]["dwell_s"]*1e6:g} us', fontsize=8); ax[i, j].axis("off")
    ax[i, 4].imshow(D.label(r["roi"]), cmap="gray"); ax[i, 4].set_title("reference carbides", fontsize=8); ax[i, 4].axis("off")
plt.tight_layout(); plt.show()''')
md("""## 2. Starter baselines (reproduced unchanged)
Fitted-threshold controls with specimen-held-out folds. Expected from the starter docs: training mean 14.26, always low 20.06, always high 20.97, quality gate 22.35, random upgrade (seed 17) 19.48 pp.""")
code('''from reliable_sem.benchmark import run
s = run(DATA, ROOT / "c3p19/kit_baseline_out", upgrade_fraction=0.5, abstain=True)
for k, m in s["policies"].items():
    print(f"{k:22s} MAE {m['mae_pp']:.2f} pp   coverage {m['coverage']:.2f}   cost {m['cost_proxy']:,.0f}")''')
md("""## 3. My estimator: multi-scale texture + intensity pixel classifier
Carbide is the *smooth* phase and brightness polarity differs between specimens and etches, so a single global threshold fails. Features per pixel (percentile-normalised, 4x-downsampled image):
Gaussian mean, local std (sigma 1,2,4,8,16) and gradient energy (sigma 2,4,8,16). One logistic-regression and one gradient-boosting model per view, trained on the two training specimens only.
Per-view leave-one-specimen-out predictions (and inner-fold predictions used for any selection/threshold) are cached in `c3p19/perview.json` (deterministic; recomputed below if missing).""")
code('''if not (ROOT / "c3p19/perview.json").exists():
    subprocess.run([sys.executable, "c3p19/perview.py"], check=True, env=os.environ)
out = subprocess.run([sys.executable, "c3p19/policy.py"], capture_output=True, text=True, env=os.environ).stdout
print(out)''')
md("""Reading the output: **bse_low + se_low (logreg+gbm)** gives 10.60 pp macro MAE at 2x the low-dwell cost, against 14.26 for the training mean and ~20 for the starter thresholds. Selecting the estimator on inner folds only gives **11.61 pp**, which is the unbiased figure (the other rows were compared on the same three specimens).
High-dwell views add ~0.2 pp for ~26x the cost. The disagreement-ranked upgrade gate matches or loses to random upgrades.""")
code('''import policy  # (re-imports the cached numbers; its prints already shown above)
P = policy
pts = {}
for name, (vs, ks) in P.EST.items():
    err = np.mean([np.mean([abs(P.est(name, r, P.outer_src()) - P.TRUTH[r]) * 100 for r in P.ROIS if P.SPEC[r] == s]) for s in P.SPECS])
    pts[name] = (np.mean([P.cost(r, vs) for r in P.ROIS]), err)
tm = np.mean([np.mean([abs(P.train_mean(s) - P.TRUTH[r]) * 100 for r in P.ROIS if P.SPEC[r] == s]) for s in P.SPECS])
fig, ax = plt.subplots(figsize=(7, 4.5))
for n, (c, e) in pts.items(): ax.scatter(c, e); ax.annotate(n, (c, e), fontsize=7)
for k, m in s["policies"].items():
    if m["mae_pp"] is not None and m["coverage"] == 1: ax.scatter(m["cost_proxy"], m["mae_pp"], marker="x", c="k"); ax.annotate("kit " + k, (m["cost_proxy"], m["mae_pp"]), fontsize=7)
ax.axhline(tm, ls="--", c="gray"); ax.text(4e5, tm + .2, "training mean", fontsize=7)
ax.set_xscale("log"); ax.set_xlabel("mean cost proxy per ROI (dwell us x pixels)"); ax.set_ylabel("macro MAE, held-out specimens (pp)"); plt.tight_layout(); plt.show()''')
md("""## 4. Sequential decision trace through `Replay`
For each held-out ROI the policy requests `bse_low`, then the cheap complementary `se_low`, estimates the fraction and a risk score (spread of the four predictions). If risk is above a threshold tau it pays for both high-dwell views; if the cheap-view risk is still above tau it flags the measurement **unreliable**. tau is the median risk of the *inner folds* of the training specimens, never of the held-out one. Cost is charged by the starter's `Replay` and labels are used only after the decision.
A wrong stop = accepted with error above 5 pp.""")
code('''import trace as T, csv
rows = T.trace()
import pandas as pd
df = pd.DataFrame(rows); print(df[["roi", "requested", "cost", "risk", "tau", "estimate", "decision", "truth", "err_pp", "wrong_stop"]].to_string(index=False))
df.to_csv(ROOT / "c3p19/decision_trace.csv", index=False)
print(json.dumps(T.summarize(rows), indent=1))''')
md("""**Result of the trace.** The rule accepts 8 of 12 regions, 5 of those are wrong stops, and the accepted-set error is *higher* than accepting everything: the risk score has no useful relationship with error (Pearson 0.05, Spearman -0.01 on 12 ROIs). Upgrading to the high views reduced the error in only 1 of the 4 upgraded regions.
So the honest conclusion is: extra **cheap** SE evidence improves the measurement; the tested reliability signal does not identify which measurements to trust, and more dwell did not help consistently.""")
md("## 5. Equal-budget random upgrades and the shift diagnostics")
code('''print(subprocess.run([sys.executable, "c3p19/shift.py"], capture_output=True, text=True, env=os.environ).stdout.split("roi ", 1)[-1][:3000])''')
md("""## 6. Failure case: a confident wrong stop
`AsCast_Detail_Nital`: predicted 0.20 vs reference 0.62 (-41.9 pp) and **accepted**. AsCast has a specimen-level bias of -18 pp (other specimens +4.8 and +4.7): its carbide fractions (0.33-0.62) lie beyond the other two specimens' training range (0.19-0.42) and the Nital detail view has opposite visual contrast. This is a distribution shift that more dwell on the same detector does not repair.""")
code('''r = "AsCast_Detail_Nital"; g = [x for x in D.regions if x["roi"] == r][0]
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
for a, (img, t) in zip(ax, [(D.image(r, "bse_low"), "bse_low"), (D.image(r, "se_low"), "se_low"), (D.label(r), "reference (0.62)"), (D.image(r, "bse_high"), "bse_high")]):
    a.imshow(img, cmap="gray"); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.show()''')
md("""## Limits
12 ROIs from 3 specimens; approximate WEKA+expert labels; cost is a dwell x pixel proxy; the policy is a batch/sequential replay on recorded data, not a validated microscope controller; estimator choices other than the nested row were looked at on the held-out specimens.
Data: HCCI SEM dataset v1 (Zenodo 10.5281/zenodo.21931379, CC BY 4.0, Bachmann, Stiefel, Mueller, Muecklich). Starter: DL4EM/michack3-reliable-sem (MIT).""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "c3p19/3_19_know_when_to_stop.ipynb"); print("written")

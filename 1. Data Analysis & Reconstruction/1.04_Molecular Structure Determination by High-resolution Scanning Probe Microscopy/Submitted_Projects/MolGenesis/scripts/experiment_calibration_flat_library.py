"""FLAT-LIBRARY VARIANT of experiment_calibration.py (sections 12, 14 and 15 of docs/confidence.md): the copy of ResolveFusion passed in must hold the
flat library and the regenerated simulated cache; all fields are re-scored against it. Otherwise identical.

Calibrate the confidence on REAL scans of known molecules, then apply it to the unknown fields.

    python -P experiment_calibration.py <path to ResolveFusion> <decoy dir> <out dir> <figures dir>

Everything calibrated so far was calibrated on simulated images. The labelled real data are small but not
nothing: 21 single scans of two known molecules (H2Pc: 6 scans + a 14-scan repeat series; PTCDA: 1 scan).
With the flat H2Pc geometry in the library (see h2pc_check.py) the true molecule is a candidate for all 21.

The confidence has one knob, the temperature T: p_k = exp(s_k / T) / sum_j exp(s_j / T), with s the match
score of candidate k for ONE scan. Small T = every bit of score difference is treated as strong evidence.
  T_sim  fitted on 1152 simulated single scans (the benchmark's noise).
  T_exp  fitted on real control scans. Honest split: fit on the 14-scan H2Pc repeat series, test on the 7
         scans of the other two image sets (H2Pc main field, PTCDA).
For a field with several scans we average the single-scan probabilities (a deliberately cautious rule: it never
multiplies evidence across scans that share a tip, a molecule and a day, so correlated scans cannot inflate it).

What this cannot see: both control molecules are alone in their core family, so the real-scan calibration
checks the CORE question only. No labelled real scan of a substituted molecule exists in the dataset we have,
so side-group confidence on real images is uncalibrated; the number given is the method's claim, unverified.
Prior: each of the 192 library molecules equally likely before seeing the image. As a sensitivity check the core
confidence is also given with each of the 19 CORES equally likely (a core is then not favoured for having more
library members); the controls are single-member cores, so that second prior would flatter them and is not used
for the calibration itself.
The posterior is closed-set: it assumes the truth is among the candidates (open_set_decoys.py says what
happens when it is not).
"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
rf, dec, out, figd = (Path(a).resolve() for a in sys.argv[1:5])
os.chdir(rf); sys.path[:0] = [str(rf), str(HERE)]
from fusion_data import FAM, GROUP, IDS, N
import rf_tools as T
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

rng = np.random.default_rng(1217)
fams = sorted(set(FAM)); FI = np.array([fams.index(f) for f in FAM]); jH = IDS.index("H2Pc_ref"); jP = IDS.index("PTCDA_ref")
import fusion_data as fd  # variant: <path to ResolveFusion> is a COPY that already holds the flat library and the regenerated simulated cache; every field is re-scored against that library

# Two priors. Primary: every library MOLECULE equally likely (what the ranking itself assumes; neutral towards the
# controls). Sensitivity: every CORE equally likely, members sharing their core's weight, so a core with 14 library
# members does not collect 14 times the probability of a core with one. Where the two disagree, the image is too weak
# to overrule how the library happens to be composed - which is itself the finding.
LOGW = -np.log(np.array([(FAM == f).sum() for f in FAM], float))
def post(s, Tm, core_prior=False): z = (s - s.max(1, keepdims=True)) / Tm + (LOGW if core_prior else 0.0); return np.exp(z - logsumexp(z, axis=1, keepdims=True))
def fit_T(s, truth):
    f = lambda lt: -np.log(np.clip(post(s, np.exp(lt))[np.arange(len(s)), truth], 1e-300, 1)).mean()
    return float(np.exp(minimize_scalar(f, bounds=(np.log(1e-4), np.log(1.0)), method="bounded").x))
def famsum(P): Q = np.zeros((len(P), len(fams))); np.add.at(Q.T, FI, P.T); return Q

# ---- simulated single scans
sim, simt = [], []
for p in sorted(Path("fusion_cache").glob("[0-9][0-9][0-9]_[01]_0.npz")):
    with np.load(p) as a: sim.append(a["free"]); simt += [int(p.stem[:3])] * len(a["free"])
sim = np.concatenate(sim); simt = np.array(simt); T_sim = fit_T(sim, simt)
Ps = post(sim, T_sim); sim_acc = float((Ps.argmax(1) == simt).mean()); sim_conf = float(Ps.max(1).mean())

# ---- real fields, library with the flat H2Pc geometry in place of the buckled one
F = {}
for path in sorted(Path("fusion_cache").glob("field_*.npz")):
    name = path.stem[6:]
    with np.load(path) as a: free, scans = a["free"].copy(), [str(s) for s in a["scans"]]
    qs = []
    for s_ in scans:
        with np.load((Path("repeat_maps") if name == "repeat" else Path("maps")) / (s_ + ".npz")) as q: qs.append({k: q[k] for k in ("Hz", "pitch", "valid", "center_yx")})
    free = fd.features(qs)[0]
    F[name] = free
truth = {"H2Pc": jH, "repeat": jH, "PTCDA": jP}
ctrl = {k: (F[k], np.full(len(F[k]), truth[k])) for k in truth}
S_all = np.concatenate([v[0] for v in ctrl.values()]); t_all = np.concatenate([v[1] for v in ctrl.values()])
S_fit, t_fit = ctrl["repeat"]; S_te = np.concatenate([ctrl["H2Pc"][0], ctrl["PTCDA"][0]]); t_te = np.concatenate([ctrl["H2Pc"][1], ctrl["PTCDA"][1]])

def report(s, t, Tm):
    P = post(s, Tm); PF = famsum(P); pick = P.argmax(1)
    return dict(n=int(len(s)), structure_right=float((pick == t).mean()), structure_stated=float(P.max(1).mean()),
                core_right=float((PF.argmax(1) == FI[t]).mean()), core_stated=float(PF.max(1).mean()),
                log_loss_truth=float(-np.log(np.clip(P[np.arange(len(s)), t], 1e-300, 1)).mean()),
                brier_structure=float(((P.max(1) - (pick == t)) ** 2).mean()), brier_core=float(((PF.max(1) - (PF.argmax(1) == FI[t])) ** 2).mean()))
T_exp_fit = fit_T(S_fit, t_fit); T_exp_all = fit_T(S_all, t_all)
bs = [fit_T(S_all[b], t_all[b]) for b in (rng.integers(0, len(S_all), len(S_all)) for _ in range(1000))]
res = dict(T_sim=T_sim, T_exp_fit_on_repeat_series=T_exp_fit, T_exp_all_21=T_exp_all, T_exp_all_ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
           ratio_exp_over_sim=T_exp_all / T_sim, ratio_ci95=[float(np.quantile(bs, .025)) / T_sim, float(np.quantile(bs, .975)) / T_sim],
           simulated_single_scans=dict(n=int(len(sim)), structure_right=sim_acc, structure_stated=sim_conf),
           real_control_scans_all21=dict(simulation_temperature=report(S_all, t_all, T_sim), experiment_temperature_in_sample=report(S_all, t_all, T_exp_all)),
           real_control_scans_heldout7=dict(simulation_temperature=report(S_te, t_te, T_sim), experiment_temperature_fitted_on_repeat=report(S_te, t_te, T_exp_fit)))
print(f"T_sim {T_sim:.4f} | T_exp (14 repeat scans) {T_exp_fit:.4f} | T_exp (all 21) {T_exp_all:.4f} ({res['T_exp_all_ci95'][0]:.4f}-{res['T_exp_all_ci95'][1]:.4f}) | ratio {res['ratio_exp_over_sim']:.1f}x")
for k in ("real_control_scans_all21", "real_control_scans_heldout7"):
    for kk, v in res[k].items(): print(f"  {k:28s} {kk:40s} n={v['n']} structure right {100*v['structure_right']:.0f}% stated {100*v['structure_stated']:.0f}% | core right {100*v['core_right']:.0f}% stated {100*v['core_stated']:.0f}% | log loss {v['log_loss_truth']:.2f} | Brier {v['brier_structure']:.3f}")

# ---- how many scans are needed? real control scans, random subsets averaged (score-mean rule = the team's Independent stage)
curve = {}
for name in ("H2Pc", "repeat"):
    s = F[name]; rows = []
    for k in (1, 2, 3, 4, 6, 10, 14):
        if k > len(s): continue
        subs = [rng.choice(len(s), k, replace=False) for _ in range(400)]
        rows.append(dict(k=k, top1=float(np.mean([s[b].mean(0).argmax() == jH for b in subs]))))
    curve[name] = rows
res["scans_needed_on_real_H2Pc"] = curve; print("top-1 vs scans averaged:", curve)

# ---- apply to every field
rows = []
for name, s in F.items():
    d = dict(field=name, scans=len(s))
    for tag, Tm in (("sim", T_sim), ("exp", T_exp_all)):
        P = post(s, Tm).mean(0); PF = famsum(P[None])[0]; k = int(P.argmax()); f = int(PF.argmax())
        inf = np.flatnonzero(FI == f); grp = {}
        for i in inf: grp[GROUP[i]] = grp.get(GROUP[i], 0) + P[i] / PF[f]
        g = max(grp, key=grp.get); order = np.argsort(-P)
        size90 = int((np.cumsum(P[order]) < .9).sum() + 1)
        if tag == "exp":
            PF2 = famsum(post(s, Tm, True).mean(0)[None])[0]; d.update(top_core_exp_core_prior=fams[int(PF2.argmax())], p_core_exp_core_prior=float(PF2.max()), p_same_core_under_core_prior=float(PF2[f]))
        d.update({f"top_structure_{tag}": IDS[k], f"p_structure_{tag}": float(P[k]), f"top_core_{tag}": fams[f], f"p_core_{tag}": float(PF[f]),
                  f"top_group_given_core_{tag}": g, f"p_group_given_core_{tag}": float(grp[g]), f"n_candidates_for_90pct_{tag}": size90,
                  f"n_cores_over_5pct_{tag}": int((PF > .05).sum())})
    if name in truth: d["truth"] = IDS[truth[name]].replace("H2Pc_ref", "H2Pc (flat geometry)"); d["p_truth_exp"] = float(post(s, T_exp_all).mean(0)[truth[name]])
    rows.append(d)
D = pd.DataFrame(rows); D.to_csv(out / "fields_experiment_calibrated.csv", index=False)
res["fields"] = rows
(out / "experiment_calibration.json").write_text(json.dumps(res, indent=1))
print(D[["field", "scans", "top_core_exp", "p_core_exp", "p_same_core_under_core_prior", "top_core_exp_core_prior", "p_core_sim", "top_structure_exp", "p_structure_exp", "p_structure_sim", "n_candidates_for_90pct_exp", "n_cores_over_5pct_exp"]].round(2).to_string(index=False))

# ---- figure
unk = D[~D.field.isin(list(truth))].reset_index(drop=True); y = np.arange(len(unk))[::-1]
fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), sharey=True)
for ax, key, title in ((axes[0], "core", "Which core?"), (axes[1], "structure", "Which exact structure?")):
    ax.barh(y + .19, 100 * unk[f"p_{key}_sim"], .36, color="#c5cdd6", label="temperature from simulated scans")
    ax.barh(y - .19, 100 * unk[f"p_{key}_exp"], .36, color="#2b6cb0", label="temperature from real control scans")
    for yi, a, b, nm in zip(y, unk[f"p_{key}_sim"], unk[f"p_{key}_exp"], unk[f"top_{key}_exp"]):
        ax.text(101, yi - .19, f"{100*b:.0f} %  {nm}", va="center", fontsize=7.5, color="#1f2933")
    ax.set_xlim(0, 100); ax.set_xlabel("stated confidence in the top pick, %"); ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[0].set_yticks(y); axes[0].set_yticklabels([f"field {f}  ({n} scan{"" if n == 1 else "s"})" for f, n in zip(unk.field, unk.scans)], fontsize=8)
axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
fig.suptitle(f"Unknown fields: confidence shrinks when the scale comes from real scans (T is {res['ratio_exp_over_sim']:.0f}x larger than in simulation)", x=.01, ha="left", fontsize=10.5, fontweight="bold", y=1.0)
fig.subplots_adjust(wspace=.75, right=.8); fig.savefig(figd / "fields_experiment_calibrated.png", dpi=150, bbox_inches="tight")

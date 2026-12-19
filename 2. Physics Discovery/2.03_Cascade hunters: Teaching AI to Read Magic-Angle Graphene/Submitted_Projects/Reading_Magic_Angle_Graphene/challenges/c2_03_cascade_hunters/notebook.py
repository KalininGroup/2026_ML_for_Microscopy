# %% [markdown]
# # 2.3 Cascade hunters: reading magic-angle graphene
# **Question.** A tunnelling map of twisted bilayer graphene shows a *cascade*: the spectral peak sticks to zero energy, then jumps away (a *reset*) near whole numbers of
# electrons per moiré cell. Which twist angle, dielectric constant ε and tunnelling ratio w0/w1 made the map? The organisers give 86 theoretical cascades to choose from.
#
# **Answer.** On simulated maps we find the right cascade every time. For real samples no parameters can be trusted, and this notebook shows why.
# One feature disagrees with the theory of the kit: near one electron per cell, the zero-bias signal, measured against its level before the dip, drops by a third or less in two samples and in the third on the hole side,
# where theory loses about 65-95 %. For the electrons of the third sample (Wong) little is left of the difference: about half, against 60 % or more. The compressibility of other samples does show a reset there (section 5), so the disagreement is about the tunnelling signal, not about the cascade as a whole.
#
# The long fits are loaded from the folder `results`; the README lists the commands that made them. Everything else is computed here.
# %%
import json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from IPython.display import Image, Markdown
import fit, t3, t3_more
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score

paper = {"wong2020": "Wong", "oh2021": "Oh", "choi2021natphys": "Choi"}
load = lambda name: json.load(open(t3.OUT / f"{name}.json"))
point = lambda r: f"{r['theta']:.2f}° / {r['eps']:g} / {r['w0w1']:.1f}"

def table(head, rows):
    return Markdown("\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows]))
# %% [markdown]
# ## 1. One map, identified
# For each cascade we fit the unknowns of the microscope (gate calibration, energy shift, blur, background). The smallest residual wins. Nothing is learned from data.
# This is a map of the hard level, fitted now.
# %%
fit.prepare()
truth = next(a for a, _ in load("dev") if a["level"] == "hard")
pe = fit.load_pseudo(truth["id"], "dev")
start = time.time(); ranking = fit.solve(np.asarray(pe["didv"], float), pe["bias"], pe["gate"])
print(f"{truth['id']}, {time.time() - start:.0f} s")
print("found ", point(ranking[0]), f"  residual {ranking[0]['cost']:.2%}")
print("truth ", point(truth))
print("second", point(ranking[1]), f"  residual {ranking[1]['cost']:.2%}")
# %%
Image("fig_fit.png")
# %% [markdown]
# *Left and centre: the map and its fit. Right: how much worse the second-best cascade fits, for all 108 maps with a known answer.*
#
# ## 2. Score on maps with a known answer
# The score is the organisers': share of answers at or next to the right grid point, hard maps counting more; 1 is perfect. The baseline is theirs too.
# %%
base, rows = Baseline(), []
for kind, name in (("dev", "Organisers' development set"), ("made", "New maps of ours, same generator")):
    R = load(kind); answers = {a["id"]: a for a, _ in R}
    maps = {a["id"]: fit.load_pseudo(a["id"], "dev") if kind == "dev" else fit.made(i)[0] for i, (a, _) in enumerate(R)}
    ours = score({a["id"]: s[0] for a, s in R}, answers); theirs = score({i: base.predict(q["didv"], q["gate"]) for i, q in maps.items()}, answers)
    right = sum(s[0]["name"] == a["cascade"] for a, s in R); margin = min(s[1]["cost"] / s[0]["cost"] for _, s in R)
    rows.append([name, f"{right} of {len(R)}", f"{ours['overall']:.3f}", f"{theirs['overall']:.3f}", f"{margin:.1f} times"])
table(["Maps", "Right cascade", "Our score", "Baseline", "Second best fits worse by at least"], rows)
# %% [markdown]
# This shows that the distortions do not destroy the information. It does not show that the method reads a real sample: our fit has the same form as the generator.
#
# ## 3. Why the whole-map fit cannot judge a real sample
# The 86 cascades come from a fast approximate solver (IPT). The kit also has an accurate reference (quantum Monte Carlo, QMC). We passed QMC spectra
# through the simulated microscope and the same fit. Their parameters are about 1.05° / 6 / 0.8; the dataset does not state them, we inferred them from the literature.
# %%
rows, control, real = [], load("t3_bias_fit"), [r for r in load("real") if r["part"] == "all"]
span = lambda c: f"{min(c):.1%}" + (f" to {max(c):.1%}" if len(c) > 1 else "")
for source, name in (("ipt 1.04/6/0.8 (control)", "Simulated from IPT, 1.04° / 6 / 0.8"), ("ipt 1.06/6/0.8 (control)", "Simulated from IPT, 1.06° / 6 / 0.8"),
                     ("qmc2 (no strain)", "Simulated from QMC, about 1.05° / 6 / 0.8"), ("qmc3 (0.15 % strain)", "Simulated from QMC, 0.15 % strain")):
    best = [r["fits"][0] for r in control if r["source"] == source]
    rows.append([name, len(best), ", ".join(sorted({point(b) for b in best})), span([b["cost"] for b in best])])
for r in real: rows.append([f"Measured, {paper[r['ds']]}, {r['site']} site, {r['panel']}", 1, point(r["fits"][0]), span([r["fits"][0]["cost"]])])
table(["Map", "Maps", "Best of the 86 cascades (twist / ε / w0/w1)", "Residual"], rows)
# %% [markdown]
# The accurate theory itself gets a wrong answer, always the same one, and a large residual. So **a large residual on a real map is not evidence against the theory**,
# and the best point is not a measurement of the sample. The real residuals are somewhat larger, so the solver's error may not be the whole story.
# %%
Image("fig_match.png")
# %% [markdown]
# *Left: measured. Centre: our best match. Right: a rival with no cascade at all, one free spectrum for all fillings, each gate column scaled (`real_match.py`).*
# %%
m = load("real_match")
for key, text in (("fits", "blur limits as in the scored task"), ("fits_wide", "extra width allowed up to 20 mV")):
    q = m[key]; print(f"{text}: the rival is better in {sum(r['no_cascade'] < r['cascade'] for r in q)} of {len(q)} fits; all three blur settings at their limit in {sum(len(r['at_limit']) == 3 for r in q)}")
print(f"12 maps made from QMC: best cascade leaves {span(m['qmc']['cascade'])}, the rival {span(m['qmc']['no_cascade'])}")
# %% [markdown]
# The rival wins on almost every real map, but also on every map made from the accurate theory: it is generous, because its spectrum is free. So the whole-map fit cannot place a real sample.
#
# Could we fit the QMC spectra to the real maps instead? We have them at one set of parameters only. The next cell shows what they leave. It also shows what wrong
# parameters leave when the solver is exactly right: the map of section 1, read with every seventh cascade of the list.
# %%
rows = [[f"QMC on the measured map, {paper[r['ds']]}", span([q["cost"] for q in r["fits"] if q["name"].startswith("QMC")])] for r in load("t3_real_qmc")]
D, V, G = np.asarray(pe["didv"], float), pe["bias"], pe["gate"]; some = {r["name"] for r in fit.IX[::7]} - {truth["cascade"]}
wrong = [fit.Fit(name, D, V, G).run(g, e, b)[0] for _, name, g, e, b in fit.coarse(D, V, G) if name in some]
rows.append([f"Right solver, wrong parameters ({len(wrong)} cascades)", span(wrong)])
table(["Fit", "Residual"], rows)
# %% [markdown]
# Wrong parameters alone can leave as much as QMC leaves on the real maps. Only a grid of accurate cascades could turn the residual into a test.
#
# ## 4. What does disagree: the depth of the reset at filling 1
# We compare one feature that needs no whole-map fit: how far the signal at zero bias falls at each reset (1 = it vanishes, 0 = no reset).
# The first table takes the highest signal *before* the dip as reference (our first rule). At filling 1 this rule is not enough, as the next cells show.
# %%
Image("fig_real.png")
# %% [markdown]
# *The second map is one fixed example of the 86 cascades, not the best match of any sample.*
# %%
F = load("t3_features"); k = [F["names"].index(f"contrast{i}") for i in (0, 1, 2)]; two = lambda v: [f"{v[i]:.2f}" for i in k]
grid = np.array(F["theory"]["T"], float)
rows = [["IPT, range of the 86 cascades", *[f"{np.nanmin(grid[:, i]):.2f} to {np.nanmax(grid[:, i]):.2f}" for i in k]], ["QMC, no strain", *two(F["qmc"])]]
rows += [[f"QMC, 0.15 % strain, {s}", *two(F["qmc_strain"][s])] for s in ("electrons", "holes")]
more = load("t3_more"); samples = [("Xiao, flat-band momentum", "0.03 %"), ("Wong, AA site", "0.1 %"), ("Oh, AA site", "0.4 %")]
rows += [[f"Measured, {n}, {q['side']} (strain {e})", *[f"{q['x'][i]:.2f} ± {q['err'][i]:.2f}" for i in k]] for n, e in samples for q in more["rows"] if q["name"] == n]
table(["Depth of the reset (first rule)", "filling 1", "filling 2", "filling 3"], rows)
# %% [markdown]
# **Is 0.00 for Wong's electrons true?** Not as "no dip". Wong et al. mark a zero-bias dip at every integer filling, also on this AA site (their Extended Data Fig. 1f: raw dI/dV at zero bias,
# about 6 K, 1 mV modulation, fillings placed on equally spaced bars). They give no depth. So we read filling 1 with three reference levels, on our normalised signal (within 4 mV) and on the raw one
# (within 1 mV): the highest signal *before* the dip; the *lower* of the two maxima beside it; the *line* that joins them. First, dips of known depth on a signal that rises like Wong's electrons:
# %%
depth = load("t3_depth"); rules = ("one side", "lower", "line"); head = ["highest before", "lower maximum", "line"]
table(["True depth", *head], [[f"{q['true']:.2f}", *[f"{q[r]:.2f}" for r in rules]] for q in depth["synthetic"] if q["background"] == "rise of Wong's electrons"])
# %% [markdown]
# The first rule returns 0 for a weak dip on a rising signal. A deep dip stays deep under all three. Now the theory and the samples:
# %%
rows = [[q["name"], q["side"], *[f"{q[s][r][0]:.2f}" for s in ("normalised, 4 mV", "as measured, 1 mV") for r in rules]] for q in depth["rows"]]
table(["Depth at filling 1", "side", *[f"normalised: {h}" for h in head], *[f"raw: {h}" for h in head]], rows)
# %%
a = depth["authors_curve"]
print("Wong, electrons, the authors' finer curve (digitised by us):", ", ".join(f"{h} {a['depth'][r]:.2f}" for h, r in zip(head, rules)), f"; minimum at filling {a['depth']['at']:.2f}")
print("The same curve with that dip filled in:                     ", ", ".join(f"{h} {a['dip_filled_in'][r]:.2f}" for h, r in zip(head, rules)))
print("Theory made worse (lowest and highest of the three rules, both strains and sides):")
for spread in (0, .05, .1):
    for how in ("spread only", "and Wong's tip height", "and Wong's rise"):
        v = [q[r] for q in depth["treated"] if q["spread"] == spread and q["how"] == how for r in rules]; print(f"  filling spread {spread:.2f} electrons, {how:21s}: {min(v):.2f} to {max(v):.2f}")
# %% [markdown]
# **Wong's electrons do dip at filling 1, by about 0.30.** The dip is about 0.1 electrons wide, as wide as one gate step of the kit's map, which therefore shows little of it. The *line* rule gives 0.70, but
# 0.58 of it remains when the dip is filled in: the signal jumps right after the dip, so this rule measures the jump. The theory made worse stays above the samples; only a spread of 0.10
# electrons together with Wong's whole rise brings it near 0.4-0.6 (with a spread of 0.05 or less, the 8-band model at 5.8 K gives 0.45-0.51 for electrons, the closest to Wong's 0.30), and Wong's signal jumps within about 0.15 electrons, which allows a spread of 0.06 at most.
#
# **Only filling 1 is a clear disagreement.** At filling 2 strained QMC comes close to the data on the hole side. At filling 3 the 86 cascades cover almost every depth.
#
# **What we claim.** In Xiao's and Oh's samples and for Wong's holes the dip is far shallower than in this theory, by the three rules above, which all need a true dip and measure it against the level before it or beside it: 0.18 or less against 0.61 or more at 11.6 K (holes at 5.8 K, other model: 0.62 or more; electrons: 0.48 or more). Against the peak that follows (lowest point within 0.4 electrons of filling 1, dip or not; key `follow` of `t3_depth.json`) theory gives 0.61-0.89 at 11.6 K and 0.48-0.71 at 5.8 K. Oh's holes (0.62-0.75) and Wong's electrons (0.55-0.79) reach it, Xiao's holes (0.28-0.45) come closer, Xiao's and Oh's electrons (0.08-0.17) stay shallow: where it comes close, the reset is a step up more than a dip. For Wong's electrons the dip is shallower
# too, but little is left of the difference. Strain is not needed for a shallow dip: Xiao's sample has almost none. This last point rests on that one sample, and three samples with different probes and temperatures cannot show a trend with strain.
#
# **Is Xiao's probe comparable?** It tunnels at one momentum, K, over about 0.2 micrometres; a scanning tip sums all momenta at one site. For: the paper finds the same behaviour at all
# momenta of the flat band, and QMC has the same depth at K as in the local signal. Against: QMC at K exists only with 0.15 % strain; at the other momentum, Γ, its hole-side depth is
# only 0.34; and the graphene tip has a structure of its own in energy.
#
# **Can the instrument hide a complete reset?** We blur the QMC map in energy (up to 15 meV) and spread its filling (up to 0.5 electrons) until the depth at filling 1 is 0.15 or less.
# If the distortion is the same at all fillings, it also fills the minimum at neutrality. If it grows with filling, as a spread of the twist angle would, it erases the resets at 2 and 3.
# %%
check = more["check"]; QMC = ("QMC, local", "QMC at K, strained"); low = lambda q: f"{q:.2f}"
rows = [[f"{n}, distorted, {s}", low(check["scan"][f"{n}, {s}"][0]), "at most 0.15", low(check["spread growing with filling"][f"{n}, {s}"]["depths"][1])] for n in QMC for s in ("electrons", "holes")]
rows += [[f"Measured, {n}, {q['side']}", low(q["neutrality"]), low(q["x"][k[0]]), low(q["x"][k[1]])] for n, _ in samples for q in more["rows"] if q["name"] == n]
table(["Map", "Depth at neutrality (theory: the deepest that remains)", "Depth at filling 1", "Depth at filling 2 (theory: spread growing with filling)"], rows)
# %%
shifted = [t3_more.neutrality_and_one(t3.real_view(d, p, dnu=x), e)[1] for d, p in (("wong2020", "fig1c_low_res"), ("oh2021", "fig1c")) for e in (1, -1) for x in np.arange(-.4, .41, .1)]
print("Depth at filling 1 (first rule) if the filling axis is wrong by up to 0.4 electrons, at most:")
print(f"  Wong and Oh {max(shifted):.2f}, Xiao {max(check['filling axis shifted by up to 0.4'].values()):.2f}")
print("Xiao without our normalisation:", {s: round(v, 2) for s, v in check["no normalisation"].items()})

def other_set(w, nu, A):
    g = np.round(np.arange(np.ceil(nu.min() * 10) / 10, nu.max() + 1e-9, .1), 1); W = np.arange(-150, 150.1, .25)
    A = np.array([np.interp(W, w, A[abs(nu - x).argmin()]) for x in g]); return t3.view(t3.TheoryCascade(W, g, A, 0 * A, {}))

folder = t3.data_dir() / "theory/qmc"; a = np.loadtxt(folder / "cascade_plot_5/A_tot.csv", delimiter=",", skiprows=1); nu, w = np.unique(a[:, 0]), np.unique(a[:, 1])
ordered = other_set(w, nu, a[np.lexsort((a[:, 1], a[:, 0])), 2].reshape(len(nu), len(w)))
eight = other_set(*[np.loadtxt(folder / "cascade_plot_1" / f) for f in ("w.dat", "nu.dat", "cascades_full.dat")])
one = lambda M: [round(t3_more.neutrality_and_one(M, e)[1], 2) for e in (1, -1)]
print("QMC at K read with lines 10 meV wide, as Xiao's, depth at filling 1:", one(t3.view(t3_more.qmc_momentum("K"), blur=(4., 1.4, 10 / 2.355))))
print("Accurate theory at other temperatures, depth at filling 1, electrons and holes:")
print("  same model, no strain: 46 K", one(t3.view(t3.qmc_cascade(6))), " 11.6 K", one(t3.view(t3.qmc_cascade(2))))
print("  5.8 K: 8-band model", one(eight), " ordered state, holes only", f"{t3_more.neutrality_and_one(ordered, -1)[1]:.2f}")
# %% [markdown]
# No distortion tried here gives what the samples show: deep at neutrality, shallow at 1, deeper again at 2 (Xiao's holes are shallow at 2 as well).
#
# **Temperature is one candidate for the difference, weaker interactions are the other (next cell); neither is proven.** A microscopist of the team finds temperature unlikely, because cooling makes the dip deeper, and names screening as a possible cause. The unordered theory of the same model is at 11.6 K, the samples at 0.25 to 6 K.
# - *For:* Choi 2021 sees the cascade grow more pronounced, and closer to the integers, from 2 to 20 K. Oh 2021 finds it weaker and broader at millikelvin than above 4 K. In the calculation of Datta 2023
#   the partial gaps at ±1 get smaller from 6 to 1.2 K. Zhang 2026 suggests a heavy liquid below about 16 K near filling 1, which adds signal at zero energy. Our coldest sample, Oh's, is the flattest (and the most strained).
# - *Against:* in the calculations of Hu 2023 (Phys. Rev. Lett. 131, 166501) the screening that would fill the dip is absent at filling ±1 down to 1-2 K; in Zhou 2024 (Phys. Rev. B 109, 045419) filling 1 is an insulator when cold with the parameters used, while other parameters may give a weakly screened metal. If they are right, cold alone could matter only below 1-2 K, not for the samples at 4 and 6 K.
#   Within one model of the kit the dip gets deeper from 46 to 11.6 K. At 5.8 K the kit has an ordered state (holes only, deep) and another model with a shallower dip; neither isolates temperature.
#
# We found no published depth at ±1 against temperature. Accurate spectra at 4 K or below, or Choi's data read at +1, would decide.
#
# **Stretch goal: two cascades outside the grid**, computed with the organisers' solver at 1.00°, w0/w1 0.7, ε 14 and 20 (`t3_beyond.py`):
# %%
far = load("t3_beyond"); rows = [["Depth at filling 1 (first rule)", f"{np.nanmin(grid[:, k[0]]):.2f} (smallest of the 86)", *[f"{far[e]['features'][k[0]]:.2f}" for e in ("14", "20")]]]
rows += [[f"Misfit (chi2), {n}, {q['n']} features", f"{q['chi2_best_grid']:.0f}", *[f"{far[e]['samples'][n]['chi2_new']:.0f}" for e in ("14", "20")]] for n, q in far["14"]["samples"].items()]
table(["", "Best of the 86", "ε 14", "ε 20"], rows)
# %% [markdown]
# Weaker interactions also make the dip shallower and bring the theory closer to every sample. It is not the explanation: the microscopists of the team call a dielectric constant above about 10 not physical for graphene on boron nitride under an STM tip, so the cause must be another. Nor is it a match: the dip stays deeper than in the samples, and only Wong's holes reach an acceptable misfit.
#
# ## 5. The four other datasets of the kit
# | Dataset | What it measures | Twist, strain, temperature (from the paper) | Same analysis? |
# |---|---|---|---|
# | Xiao 2026 | Tunnelling from a graphene tip at one momentum | 1.10°, 0.03 ± 0.02 %, 4 K | Yes: section 4 |
# | Zhang 2026 | Planar tunnelling through hBN, average over the device; also the chemical potential | 1.06°, not measured (0.1 % in their model), 0.3 K | Runs, but the result has no meaning |
# | Hu 2025 | Light reflected by a WSe2 layer: follows the compressibility | 1.09°, not given, 1.7 K | No tunnelling |
# | Yu 2022 | Local compressibility, scanning transistor | 1.06° and 1.09°, not given, 1.7 K (zero field) | No tunnelling |
#
# **Xiao, electrons:** the windows where the peak sits at zero lie where QMC has them; only the depth fails. At the Γ momentum the paper reports no cascade, so we draw nothing from it.
#
# **Zhang:** electrons need a phonon of about 22 meV to tunnel, so there is almost no signal at zero bias.
# %%
x = next(q for q in more["rows"] if q["name"] == samples[0][0] and q["side"] == "electrons")
print("Misfit of Xiao, electrons, against QMC (chi2 / number of features):", {g: f"{c:.0f} / {n}" for g, (c, n) in x["chi2 QMC, local"].items()})
print(f"Zhang: signal within 4 mV of zero is {check['planar: signal within 4 mV / at 26-35 mV']:.1%} of the signal at 26-35 mV, and negative at {check['planar: share of negative zero-bias signal']:.0%} of the fillings")
# %% [markdown]
# **Compressibility: an exception that counts.** A reset appears as a peak of dμ/dν. Zhang infers it from the phonon-assisted tunnelling current, the others without tunnelling.
# This is a different test, chosen after we saw that the first one does not apply. Height of the peak above its sides, in meV per electron and cell (Hu: meV of photon energy, another scale):
# %%
mu = load("t3_mu"); rows = [["IPT, range of the 86 cascades", "", *[f"{a:.0f} to {b:.0f}" for a, b in zip(mu["ipt"]["low"], mu["ipt"]["high"])]]]
rows += [[f"{q['name']}, {q['angle']}°" + (f", {q['T']} K" if q["T"] != "n/a" else ""), q["side"], *[f"{a:.1f} ± {b:.1f}" for a, b in zip(q["swing"], q["err"])]] for q in mu["rows"] if np.isfinite(q["swing"][0])]
table(["Sample", "Side", "filling 1", "filling 2", "filling 3"], rows)
# %% [markdown]
# On the electron side **every sample has a reset at filling 1**, in Zhang, Hu and Zondiner's curves as strong as at filling 2. On the hole side it is weak, or displaced by more than 0.45 electrons.
# These are other samples than Wong's, Oh's and Xiao's. If all behave alike, the cascade is present at filling 1 and only the drop of the zero-bias signal is weak; if not, the samples differ. We cannot tell which. All peaks are smaller than in IPT, but the kit has no accurate chemical
# potential, so we cannot say how much of that is the solver's error.
#
# ## 6. The four criteria of task 3
# The kit judges the argument on: the features that drive the fit; whether Wong 2020 and Oh 2021 land at the same point; the solver bias, checked against QMC before reading ε; code that reproduces the fit.
# %%
print("1. Share of the misfit by group, best of the 86 cascades (all features; solver bias counted as error)")
for n, q in F["samples"].items():
    if "AA" in n and "fine" not in n:
        p = np.array(q["fits"]["systematic/all"]["pulls"], float) ** 2
        print(f"   {n:18s}", {g: f"{np.nansum([v for v, m in zip(p, F['names']) if t3.GROUP[m] == g]):.0f}" for g in ("windows", "branches", "contrast")})
print("2. Wong against Oh, feature by feature (chi2 on number of features); first line: two maps of the same spot")
for n, q in F["pairs"].items(): print(f"   {n}: {q['chi2']:.0f} on {q['n']}")
b = dict(zip(F["names"], F["bias"])); print("3. IPT minus QMC, same parameters:", {n: round(b[n], 2) for n in ("onset1", "reset1", "contrast1", "gap0")}, "; QMC spectra are read as", F["qmc_as_sample"]["all"]["best"], "from the features")
print("4. Blind fit of Xiao, same code:", {n: (q["best"], f"{q['n_region']} of 86 cascades allowed") for n, q in check["blind fit, Xiao flat-band momentum"].items() if n.startswith("electrons")})
# %% [markdown]
# 1. **Features.** The depth of the resets is the largest misfit in three of four cases; for Wong's electrons it is the window positions. Branch energies decide nothing once the solver error is counted.
# 2. **Consistency: no.** The two maps differ far more than two maps of one spot. The papers give 1.06°, 0.1 % strain and 1.13°, 0.4 %: not the same spot, so they need not agree.
# 3. **Solver bias: checked.** It moves ε by 2 to 4 grid units, so we read no ε. It was measured at one point only.
# 4. **Code: reproduces the fit** from the spectra, without reading the authors' angles. Some strain values had been seen before.
#
# ## 7. What we refuse to claim
# - **No trusted twist angle, ε or w0/w1 for a real sample.** The kit asks for best points: `submission_task3.py` writes them with wide errors, but section 3 shows that such a number is wrong even for the accurate theory.
# - **Not that the model itself fails.** The dip at filling 1 disagrees with the cascades of the kit, which are at 5.8 K or warmer; two of our three samples were measured colder. Weaker interactions than in the 86 cascades reduce the difference too.
# - **Not that the solver's error is known everywhere.** It was measured at one point, with parameters that we inferred.
# - **Not that the perfect score carries over to real microscopes.**

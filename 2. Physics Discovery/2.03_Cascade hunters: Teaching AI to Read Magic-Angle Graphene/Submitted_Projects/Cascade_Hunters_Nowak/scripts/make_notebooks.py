"""Build the starter notebooks (run: python scripts/make_notebooks.py; then execute them to fill the outputs)."""
import nbformat as nbf
from pathlib import Path

SETUP = '''# On Colab: install the starter kit first (uncomment)
# !pip install -q "cascade-hunters @ git+https://github.com/omniscale-ai/cascade-hunters"
# The dataset (~300 MB) is downloaded on first use from https://huggingface.co/datasets/omniscale-ai/cascade-hunters
# To use a local copy instead: import os; os.environ["CASCADE_HUNTERS_DATA"] = "/path/to/cascade-hunters"
import numpy as np, matplotlib.pyplot as plt
import cascade_hunters as ch
from cascade_hunters.style import show'''

NB = {
"00_quickstart": [
("md", """# 00 · Quickstart: a real cascade next to a theoretical one

Near the magic angle (~1.1°) the flat bands of twisted bilayer graphene are so narrow that electron–electron repulsion dominates.
Scanning tunnelling spectroscopy (dI/dV versus bias and gate) then shows a **cascade**: as the gate adds electrons, the spectral peak
locks to the Fermi energy (zero bias), stays there, and then jumps away at almost every integer filling ν.

Here we load one measurement (Wong et al., Nature 2020) and one theoretical cascade (THF model + DMFT/IPT) and put them side by side.
Convention: **energy on x, filling or gate on y**; graphite = experiment, blue = theory, red = pseudo-experiment."""),
("code", SETUP),
("code", """exps = ch.list_experiments()
exps"""),
("code", """e = ch.load_experiment("wong2020", "fig1c_low_res")
print(e["panel_meta"]["description"])
print("twist angle:", e["panel_meta"]["twist_angle_deg"], "deg;  calibration:", e["panel_meta"]["gate_to_filling"])
nu_exp = ch.io.gate_to_nu(e["gate"], e["panel_meta"])"""),
("code", """idx = ch.theory_index()
print(len(idx), "theoretical cascades; parameters:", sorted({r['theta'] for r in idx}), sorted({r['eps'] for r in idx}), sorted({r['w0w1'] for r in idx}))
th = ch.load_theory("th1.06_xi10_eps6")     # theta = 1.06 deg, gate distance 10 nm, dielectric constant 6, w0/w1 = 0.8
sel = np.abs(th.w) <= 75"""),
("code", """fig, ax = plt.subplots(1, 2, figsize=(12, 5))
show(ax[0], e["bias"], nu_exp, e["didv"], "exp"); ax[0].set(title="Experiment: Wong et al. 2020, dI/dV", xlabel="bias (mV)", ylabel="filling ν (from the gate calibration)")
show(ax[1], th.w[sel], th.nu, (th.Af + 0.1 * th.Ac)[:, sel].T, "theory"); ax[1].set(title="Theory: THF + DMFT (IPT), A(ω, ν)", xlabel="ω (meV)", ylabel="filling ν")
for a in ax: a.set_ylim(-4, 4)
plt.tight_layout()"""),
("md", """**What to look at:** the bright ridge crosses zero energy, sticks to it over a range of ν (a *pinned window*), then resets.
Theory and experiment share the pattern but not the details: the window widths, the depth of the branches and the reset positions differ.
Making this comparison quantitative, and finding which theory point matches which sample, is the challenge.

Next: `01_pseudo_experiments.ipynb` (what a microscope does to a theoretical spectrum)."""),
],
"01_pseudo_experiments": [
("md", """# 01 · Pseudo-experiments: theory as a microscope would see it

A real dI/dV map is not the spectral function. The measurement broadens it (temperature, lock-in), adds noise, and distorts the axes:
the gate-to-filling calibration is known only roughly, the bias has an offset, and the tip itself gates the sample.
The **pseudo-experiments** are theory cascades passed through such a forward model; their true parameters are known to us and hidden in the test split.

Four distortion profiles × three levels (easy ×0.5, medium ×1 ≈ typical of real data, hard ×2):"""),
("code", SETUP + "\nfrom cascade_hunters.forward import PROFILES, LEVELS, FAMILIES, params_for, make_pseudo, Grid"),
("code", """for p, fams in PROFILES.items(): print(f"{p:14s}", ", ".join(fams))"""),
("code", """th = ch.load_theory("th1.06_xi10_eps6")
fig, axs = plt.subplots(len(PROFILES), len(LEVELS), figsize=(13, 13), sharex=True, sharey=True)
for i, prof in enumerate(PROFILES):
    for j, (lev, scale) in enumerate(LEVELS.items()):
        rng = np.random.default_rng(10 * i + j)
        pe = make_pseudo(th, params_for(PROFILES[prof], scale, rng, jitter=(0.7, 1.3)), Grid.like("wong2020-low"), rng, max_nu_gap=0.151)
        show(axs[i, j], pe["bias"], pe["gate"] / 9.5, pe["didv"], "pseudo")
        axs[i, j].set_title(f"{prof}, {lev}", fontsize=9)
for a in axs[-1]: a.set_xlabel("bias (mV)")
for a in axs[:, 0]: a.set_ylabel("nominal ν = V_g / 9.5 V")
plt.tight_layout()"""),
("md", """Random noise barely hides the cascade; what makes matching hard is the **miscalibration** of the axes (gate offset and lever arm,
non-linear gate, bias offset, tip-induced gating). A good method must fit these nuisance parameters together with the physics.

The dataset already contains 300 such maps: `pseudo/dev` (60, answers in `answers.csv`) and `pseudo/test` (240, answers hidden)."""),
("code", """ids = ch.pseudo_ids("dev"); ans = ch.dev_answers()
pe = ch.load_pseudo(ids[0], "dev"); print(pe["meta"]); print("answer:", ans[ids[0]])
fig, ax = plt.subplots(figsize=(6, 5)); show(ax, pe["bias"], pe["gate"], pe["didv"], "pseudo"); ax.set(xlabel="bias (mV)", ylabel="gate (V)")"""),
],
"02_baseline": [
("md", """# 02 · Baseline: the bar to beat

The baseline assumes the nominal gate calibration (ν = V_g / 9.5 V), normalises each gate column, smooths along bias and picks the
theory cascade with the highest Pearson correlation. It ignores the miscalibration, so it fails exactly where the real difficulty is."""),
("code", SETUP + "\nfrom cascade_hunters.baseline import Baseline\nfrom cascade_hunters.score import score, report"),
("code", """B = Baseline()          # renders all 86 theory cascades once (a few seconds)
sub = {}
for pid in ch.pseudo_ids("dev"):
    pe = ch.load_pseudo(pid, "dev")
    p = B.predict(pe["didv"], pe["gate"])
    sub[pid] = dict(id=pid, theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"])
print(report(score(sub, ch.dev_answers())))"""),
("md", """**Scoring:** per level, *exact* = all of (θ, ε, w0/w1) right; *near* = |Δθ| ≤ 0.02°, |Δε| ≤ 1 and the same w0/w1.
The overall score is the near-hit rate weighted easy 1 : medium 2 : hard 3. If you give uncertainties (`theta_sigma`, `eps_sigma`),
we also report how often the truth lies within 2σ — honest uncertainties count.

On the 240 test maps the baseline gets (exact / near): easy 90/100 %, medium 68/89 %, hard 62/80 % (from the generation run).

**Write a submission** for the test split — one row per pseudo-experiment:"""),
("code", """import csv
rows = []
for pid in ch.pseudo_ids("test"):
    pe = ch.load_pseudo(pid, "test"); p = B.predict(pe["didv"], pe["gate"])
    rows.append(dict(id=pid, theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"]))
with open("my_submission.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "theta", "eps", "w0w1"]); w.writeheader(); w.writerows(rows)
len(rows)"""),
("md", """Ideas that beat it: fit the gate map and bias offset; use features (pinned windows, resets, branch depth) instead of raw pixels;
simulation-based inference with the forward model in `cascade_hunters.forward`; surrogates trained on the grid; uncertainty from the posterior.
Then ask the real question: **where do the real samples land, and where does the theory fail?**"""),
],
"03_run_the_solver": [
("md", """# 03 · Compute new theory points with the solver

The theory cascades come from [tbg-ipt](https://github.com/omniscale-ai/tbg-ipt): the topological heavy-fermion (THF) model of twisted
bilayer graphene solved with single-site DMFT and a real-axis IPT impurity solver (MIT licence).
One filling point takes ~10 s to a few minutes; a full cascade (ν = 0…4 in steps of 0.1) takes ~20 minutes on 12 cores.
The dataset grid covers θ = 1.00–1.10°, ε = 4–10, w0/w1 = 0.7–0.9; with the solver you can compute points between the grid nodes."""),
("code", """# Install the solver (numpy 1.26 or 2.x, scipy, numba)
!git clone -q https://github.com/omniscale-ai/tbg-ipt 2>/dev/null || true
!pip install -q numba scipy matplotlib"""),
("code", SETUP + """
from cascade_hunters.params import write_params
P = write_params("params.json", theta=1.05, eps=5.5, w0w1=0.8)   # between grid nodes: linear in theta, w0/w1; interactions ~ 1/eps
P["thf"]"""),
("code", """# One filling point, Lorenzo's mean field (IPT_TERMS=lmf), T = 11.6 K, as for the grid
!IPT_TERMS=lmf IPT_PARAMS=params.json python tbg-ipt/src/dmft_ipt.py 1.5 --T 11.6 --maxit 200 --out nu_1.5.npz | tail -2"""),
("code", """r = np.load("nu_1.5.npz")
w = r["w"]; A_f = -r["Gloc"][:, 8:].imag.sum(1) / np.pi; A_c = -r["Gloc"][:, :8].imag.sum(1) / np.pi
plt.plot(w, A_f, label="f"); plt.plot(w, A_c, label="c"); plt.xlim(-100, 100); plt.xlabel("ω (meV)"); plt.legend(); plt.title("A(ω) at ν = 1.5")"""),
("md", """A whole cascade (≈ 20 min on 12 cores; set the number of threads with `IPT_NPROC`):

```
IPT_TERMS=lmf IPT_PARAMS=params.json python tbg-ipt/src/sweep.py --start 0 --stop 4 --step 0.1 --T 11.6 --dir my_cascade
```
Each `nu_*.npz` holds `w`, `Gloc` (12 orbitals: 8 c then 4 f), `sig`, `mu`, `nf`, `converged`.
Feed it to the forward model with `cascade_hunters.forward.TheoryCascade.load("my_cascade")`."""),
],
}

out = Path(__file__).resolve().parents[1] / "notebooks"
for name, cells in NB.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
    nbf.write(nb, out / f"{name}.ipynb")
    print("wrote", name)

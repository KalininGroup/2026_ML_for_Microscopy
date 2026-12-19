"""Generate the Colab notebooks for Tasks A and B (edit here, then run: python build_task_notebooks.py)."""
import json
from pathlib import Path

REPO = "FreeedericSchubert/michack3-team"
HERE = Path(__file__).resolve().parent


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def save(name, cells, gpu=False):
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
            "colab": {"provenance": []}}
    if gpu: meta["accelerator"] = "GPU"; meta["colab"]["gpuType"] = "T4"
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": cells}
    (HERE / name).write_text(json.dumps(nb, indent=1))
    print("wrote", name)


CLONE = md(f"""
## 0. Get the code (private repo)
One-time setup: on GitHub make a **fine-grained personal access token** (Settings → Developer settings →
Fine-grained tokens) with access to `{REPO}` only, permission *Contents: Read and write*.
In Colab click the 🔑 (Secrets) icon on the left, add a secret named `GH_TOKEN` with the token, and enable
notebook access. The token is never printed or saved in the notebook.
"""), code(f"""
import os, subprocess
from google.colab import userdata
tok = userdata.get("GH_TOKEN")
url = f"https://x-access-token:{{tok}}@github.com/{REPO}.git"
if not os.path.exists("/content/michack3-team"):
    subprocess.run(["git", "clone", "-q", url, "/content/michack3-team"], check=True)
else:
    subprocess.run(["git", "-C", "/content/michack3-team", "pull", "-q"], check=True)
%cd /content/michack3-team/ff22
!git log --oneline -3
""")

PUSH = md("""
## Save results to the repo
Set your own name/e-mail once (any GitHub no-reply address works), then commit only result files.
"""), code("""
!git config user.name  "YOUR NAME"
!git config user.email "YOUR_GITHUB_ID@users.noreply.github.com"
!git add -f md_thr_*.json ed_angle_*.json 2>/dev/null; git status --short
!git commit -qm "Task A: threshold MD results" && git push -q && echo pushed
""")

# ---------------- Task A ----------------
A = [md("""
# Task A: displacement threshold by MD (MACE, GPU)
**Question.** How much kinetic energy must the electron beam give a carbon atom next to a Si dopant to knock it
out (sputter) or make the Si jump? This energy, the *displacement threshold* E_d, links the force field to the
dynamics we see in the STEM video. From the images we inferred **E_d ≈ 16.4–17.1 eV** for the C next to a 3-fold Si.
The MD here is the independent check.

**What the script does** (`ff22/md_threshold.py`, ~60 lines, worth reading): takes a relaxed graphene cell
(`models/*.extxyz`, 160 atoms), gives one atom a velocity along ±z (the beam direction) with energy E, runs NVE MD
with the MACE-MP-0 foundation potential (VelocityVerlet, 0.25 fs, 120 fs) and classifies the outcome as
`sputter`, `rearranged` or `none`. Bisection in E gives the threshold to 0.5 eV.

GROMACS analogy: this is a short NVE run (`integrator = md-vv`) with a single atom given an initial velocity;
MACE plays the role of the force field. Runtime → Change runtime type → **T4 GPU**.
"""), *CLONE, code("""
!pip -q install mace-torch
!nvidia-smi -L
"""), md("""
## 1. One test kick (should take < 1 min on GPU)
`si_nb` = C neighbour of the Si; `1` = kick along +z, the side the Si bulges to (the beam exits on the Si side);
`-1` = the opposite side. Both happen in the experiment (a Si can bulge up or down), so we need both.
`18 18` = a single run at 18 eV.
"""), code("""
!DEVICE=cuda TFS=120 python md_threshold.py si_nb 1 18 18
"""), md("""
## 2. The three bisections (pristine C, Si neighbour +z, Si neighbour −z)
Each writes `md_thr_<case>_<p|m>.json`. Literature value for pristine graphene at 0 K is about 21–22 eV.
"""), code("""
!DEVICE=cuda python md_threshold.py pristine 1
!DEVICE=cuda python md_threshold.py si_nb 1
!DEVICE=cuda python md_threshold.py si_nb -1
"""), md("""
## 3. Look at a trajectory
`TRAJ=1` writes `traj_*.traj` (one frame per fs). Download it (Files panel) and open in OVITO, or convert to
`.xyz` for VMD with the cell below.
"""), code("""
!DEVICE=cuda TRAJ=1 python md_threshold.py si_nb 1 18 18
from ase.io import read, write
import glob
for f in glob.glob("traj_*.traj"):
    write(f.replace(".traj", ".xyz"), read(f, ":")); print("wrote", f.replace(".traj", ".xyz"))
"""), md("""
## 4. Your tasks (see the plan doc)
1. **Convergence:** rerun one bisection with `TFS=200` and with `DT` 0.1 fs (edit line `TFS, DT = ...`). Does the
   threshold move by more than 0.5 eV?
2. **Temperature (spread only):** the experiment is at ~300 K. Add thermal velocities before the kick
   (`from ase.md.velocitydistribution import MaxwellBoltzmannDistribution`, `MaxwellBoltzmannDistribution(a, temperature_K=300, rng=np.random.default_rng(seed))`),
   then run 10 seeds per case. Report the **std** of the threshold as its uncertainty, but keep the **0 K threshold** as
   the value of E_d. Reason: our cross-section code (`mf.py`) already averages over the atom's thermal motion along the
   beam, so a thermal shift of E_d itself would count the temperature twice. GROMACS analogy: you would not add a
   thermostat to a run whose analysis already integrates over the Boltzmann distribution.
3. Put the numbers in a small table (case, direction, T, threshold ± std, n seeds).
"""), md("""
## 5. Angle-resolved kicks (main GPU job, ~1-2 h)
The electron does not always hit the nucleus head-on. A recoil at angle θ from the beam axis gets less energy,
T = T_max cos²θ (T_max = 20.1 eV for C at 100 kV), and pushes the atom partly sideways: toward the Si (φ = 0), sideways
(φ = 90°) or away from it (φ = 180°). The threshold E_d(θ, φ) depends on the direction, and the cross-section is an
average over all directions. `md_angles.py` runs the bisection on the grid θ = 10, 20, 30° × φ = 0, 90, 180° for both
sides (needs the θ = 0 results of step 2). It first tests the highest energy the beam can deliver at that angle; if nothing
happens there, that direction is inactive and costs only one run. It skips results that exist, so you can rerun it after
a Colab disconnect. `ed_angle.py` then turns the table into a predicted Si jump probability per frame and compares it
with the movie (p ≈ 0.15-0.19).
"""), code("""
!DEVICE=cuda python md_angles.py si_nb
!python ed_angle.py si_nb
"""), *PUSH]
save("A_threshold_md.ipynb", A, gpu=True)

# ---------------- Task B ----------------
B = [md("""
# Task B: how often does the Si jump? (statistics on tracked displacements)
**Data.** A 50-frame HAADF-STEM movie of Si-doped graphene (100 kV, 33.5 s per frame) with atom coordinates and
C/Si labels (public challenge data). For every Si we measured how far it moved between consecutive frames
(`ff22/si_disp.pkl`: dict with keys `3f` (3-fold Si), `edge`, `4f+`; each a list of `(frame, displacement_Å)`).

**Question.** Small displacements are noise: localisation (σ ≈ 0.08 Å per coordinate in a single frame) plus
frame-to-frame registration error; a real jump (bond inversion) moves the Si by ~1–2.9 Å.
**Noise reference** (`ff22/c_noise.npz`): the same measurement on C atoms far from any Si, which do not jump at 100 kV.
Their frame-to-frame scatter is σ ≈ 0.30 Å per coordinate (n = 7173 C over 48 frame pairs; Rayleigh-like, median 0.33 Å;
0.3 % move > 1.1 Å, so the noise tail barely reaches the jump bin). C is dimmer than
Si, so this is an upper bound for the Si noise. Fit a **mixture model** (noise + jump + far/lost) and get the jump probability
per frame with an honest confidence interval. That number becomes a cross-section and then E_d.
Currently we use hard bins (jump = 1.1–2.9 Å) → p = 0.151 (68 % CI 0.127–0.174) for 3-fold Si.
Runtime: CPU is fine.
"""), *CLONE, code("""
!python ../data/get_data.py
import sys, pickle, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, "."); from common import load, PX
S, frames = load()
print(S.shape, "frames; atoms in frame 0:", len(frames[0]), "; px =", PX, "Å")
f = frames[0]
plt.figure(figsize=(6, 6)); plt.imshow(S[0], cmap="gray")
for cls, col in [(0, "c"), (1, "r")]:
    m = f[:, 2] == cls; plt.scatter(f[m, 1], f[m, 0], s=4 if cls == 0 else 30, c=col)
plt.title("frame 0: C (cyan), Si (red)"); plt.axis("off");
"""), code("""
D = pickle.load(open("si_disp.pkl", "rb"))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
for a, (k, v) in zip(ax, D.items()):
    d = np.array(v)[:, 1]
    a.hist(np.log10(d), bins=40); a.set_title(f"{k}: n={len(d)}"); a.set_xlabel("log10 displacement / Å")
    for x in (0.5, 1.1, 2.9): a.axvline(np.log10(x), c="k", ls=":")
"""), code("""
C = np.load("c_noise.npz")  # frame, dx, dy, d (Å), d_si (distance to nearest Si, Å)
sig = np.sqrt(np.mean(np.r_[C["dx"], C["dy"]] ** 2)); print(f"C noise: n={len(C['d'])}, sigma per coordinate {sig:.3f} Å")
r = np.linspace(0, 1.5, 200); plt.figure(figsize=(5, 3))
plt.hist(C["d"], bins=60, density=True, alpha=.6, label="C (noise reference)")
plt.hist(np.array(D["3f"])[:, 1].clip(0, 1.5), bins=60, density=True, histtype="step", label="3-fold Si")
plt.plot(r, r / sig**2 * np.exp(-r**2 / (2 * sig**2)), "k", label=f"Rayleigh σ={sig:.2f}"); plt.xlabel("displacement / Å"); plt.legend();
"""), md("""
## Starter: Gaussian mixture on log10(displacement)
Choose the number of components by BIC. Then: probability per frame that a Si jumps = weight of the jump component.
"""), code("""
from sklearn.mixture import GaussianMixture
d = np.array(D["3f"])[:, 1]; X = np.log10(d)[:, None]
for n in (1, 2, 3, 4):
    g = GaussianMixture(n, n_init=10, random_state=0).fit(X)
    print(n, "BIC %.1f" % g.bic(X), "means(Å)", np.round(10 ** g.means_.ravel(), 2), "weights", np.round(g.weights_, 3))
"""), md("""
## Your tasks
1. **Physically motivated mixture** instead of free Gaussians: noise = Rayleigh distribution (fit σ; the C reference
   gives ≈0.30 Å as an upper bound, or use the C histogram directly as the noise shape), jump = Gaussian near the
   expected jump length (~1.4–2.5 Å), outlier = broad.
   Fit by maximum likelihood (`scipy.optimize.minimize`).
2. **Uncertainty:** block bootstrap over frames (resample blocks of 5 consecutive frames, refit, 1000×,
   report 16/84 percentiles). The `frame` index is the first element of each tuple.
3. Compare to the hard-bin result p = 0.151 and say which events change category.
4. Same for `edge` and `4f+`.
"""), PUSH[0], code("""
!git config user.name  "YOUR NAME"
!git config user.email "YOUR_GITHUB_ID@users.noreply.github.com"
# save your results first, e.g. json.dump(..., open("jump_mixture.json", "w"))
!git add -f jump_mixture*.json *.png 2>/dev/null; git status --short
!git commit -qm "Task B: mixture model results" && git push -q && echo pushed
""")]
save("B_si_jump_stats.ipynb", B)

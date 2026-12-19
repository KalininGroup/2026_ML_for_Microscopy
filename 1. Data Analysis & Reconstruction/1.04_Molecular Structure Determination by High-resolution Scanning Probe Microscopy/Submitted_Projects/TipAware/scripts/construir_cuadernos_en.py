"""Builds the public notebooks in English (notebooks/en/) and executes them.

01 and 02 are the English versions of the Spanish notebooks in notebooks/ (same code and tables, translated text and
labels; 02 uses the slides' _en figures and adds a note on what came later).
03 is new: a guided reading of the machine-learning step (scripts/p21_ml_sitio.py) from results/tables/p21_ml_*.
No notebook computes anything: they read tables and figures.

Usage: python scripts/construir_cuadernos_en.py      (needs nbformat and nbconvert; 01 needs data/processed)
"""
import sys
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).parents[1]
OUT = ROOT / "notebooks/en"

SETUP = '''from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import Image, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "configs").is_dir())
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots

plots.style()
T = ROOT / "results/tables"
F = ROOT / "results/figures" if (ROOT / "results/figures").is_dir() else ROOT / "figures"'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


# ---------------------------------------------------------------- 01
NB01 = [
    md('''
# Δf(x, y, z) stacks and height map

**TipAware · Challenge 1.4 · data and first simulator-free descriptor**

This notebook shows the organised data of the three working molecules and a first physical descriptor that needs no
simulator: the height at which Δf(z) reaches its minimum at each pixel.

| Folder | Molecule (Fig. 10 of the PSJ article) | Role |
|---|---|---|
| M4 | 4 | target: COOH and two R groups (–CH₃? –NH₂?) |
| M1 | 13 | target: possible aldehyde and three R groups |
| M5 | 6 | control: no pending R groups |

The notebook **does not compute**: it reads what `scripts/p1_construir_pilas.py` writes with `configs/pilas.yaml`.
Re-running it needs the stacks built from the raw data (not redistributed; see the README):

```bash
python scripts/fase1_inventario.py && python scripts/p1_construir_pilas.py
```
'''),
    code(SETUP + '''
from afmstruct.preprocess import Stack

cfg = yaml.safe_load(open(ROOT / "configs/pilas.yaml"))
MOLECULES = list(cfg["moleculas"])
stacks = {m: Stack.load(ROOT / cfg["salida_pilas"], m) for m in MOLECULES}
zmin = {m: dict(np.load(ROOT / cfg["salida_descriptores"] / f"{m}_zmin.npz")) for m in MOLECULES}
drift = pd.read_csv(ROOT / cfg["deriva_csv"])
summary = pd.read_csv(ROOT / cfg["resumen_csv"]).set_index("molecula").rename_axis("molecule")'''),
    md('''
## 1. What each stack contains

Each original file is a mosaic: only the pixels where the height channel matches the setpoint were measured in that
scan. A stack gathers the full-window scans that share a window, cropped to the common area and sorted by height.
**Z is the piezo position: its origin is unknown and larger Z means the tip is farther away.**
'''),
    code('''
cols = {"fig10": "Fig. 10", "n_cortes": "slices", "z_min_A": "Z min (Å)", "z_max_A": "Z max (Å)",
        "paso_z_mediana_A": "step (Å)", "ancho_A": "width (Å)", "alto_A": "height (Å)",
        "ruido_Hz_mediana": "noise (Hz)", "deriva_fiable_max_A": "max measured drift (Å)"}
summary[list(cols)].rename(columns=cols).round(2)'''),
    md('''
## 2. The slices

From closest to farthest. Light grey = larger Δf (more repulsive). Contrast is set per slice to show the shape; the
Hz range is in each title.
'''),
]
for m in ["M4", "M1", "M5"]:
    NB01 += [md(f"### {m}"), code(f'plots.montage(stacks["{m}"]);')]
NB01.append(md('''
## 3. Quality: noise, substrate level and drift

- **Noise**: spread between neighbouring pixels of adjacent scan lines, at the window edge, away from the molecule.
  Along the line pixels are correlated, and that direction underestimates the noise 2–3 times.
- **Substrate level**: median Δf at that same edge. It rises with Z in the three molecules.
- **Drift**: lateral shift between two scans taken at the *same* height setpoint. Only pairs whose correlation after
  overlay is 0.8 or more are accepted. M4 has no usable pairs.
'''))
for m in ["M4", "M1", "M5"]:
    NB01 += [md(f"### {m}"), code(f'plots.quality(stacks["{m}"], drift[drift.molecula == "{m}"]);')]
NB01.append(md('''
## 4. Height map z*

As the tip approaches, Δf first drops (attraction) and then rises (repulsion). The height z* of the minimum is larger
where the atom below is higher, so the map z*(x, y) is a relief of the molecule that **depends on no simulator**.

Four panels per molecule:
1. the closest slice, for reference;
2. z* relative to the lowest point (darker blue = higher). Light grey: pixels with no minimum inside the measured
   range (substrate, or areas the stack did not get close enough to);
3. statistical uncertainty of z*, propagating the measured noise with 40 replicas;
4. how much z* changes if the slices are registered to each other to compensate drift.
'''))
for m in ["M4", "M1", "M5"]:
    NB01 += [md(f"### {m}"), code(f'plots.zmin_figure(stacks["{m}"], zmin["{m}"]);')]
NB01 += [
    code('''
cols = {"zmin_frac_valida_en_molecula": "molecule pixels with a minimum", "zmin_sigma_mediana_A": "statistical uncert., median (Å)",
        "zmin_dif_registro_mediana_A": "change on registration, median (Å)", "zmin_dif_registro_p95_A": "change on registration, p95 (Å)"}
summary[list(cols)].rename(columns=cols).round(3)'''),
    md('''
## 5. What this notebook supports and what it does not

**Observed**
- Noise per pixel is 0.20–0.25 Hz in the three molecules.
- There is real lateral drift. M1: 0.28 Å in 1.6 h and 0.67 Å in 5.6 h. M5: about 3 Å in 11 h. Stacks take 3–8 hours.
- Two scans at the same height setpoint, hours apart, do not give the same contrast: the Δf maximum changes by 15–60 %.
- The statistical uncertainty of z* is a hundredth of an ångström. The change of z* on registering the slices is ten
  times larger.
- In M5 the three closest slices are excluded: between scans 764 and 765 the substrate level jumps from 0.7 to 2.7 Hz.

**Interpretation**
- The error of z* is dominated by drift, lateral and vertical, not by noise. The statistical figure alone would give
  false confidence.
- The Z axis of each stack is distorted by an amount comparable to the step between slices (tenths of an ångström).
- Slice-to-slice registration is not validated: it gives shifts of the same order as the measured drift, but contrast
  changes with height and the error it adds is unknown.

**Limits**
- The parabolic fit of the minimum has a bias of up to 0.06 Å where the Z step is 0.2 Å (synthetic test in
  `tests/test_pilas.py`).
- z* is not corrected for the oscillation amplitude, which we do not know.
- The threshold that lets the short-window scans of M4 in was set with the data in view.
'''),
]

# ---------------------------------------------------------------- 02
NB02 = [
    md('''
# Molecule 4: method, validation and result at the site

**TipAware · Challenge 1.4 · simulation checks, synthetic test, the site on the measured stack, Δf(z) point spectra, PTCDA**

This notebook does not compute: it reads the tables and figures in `results/` written by scripts `p2_*` to `p10_*`
with `configs/simulacion.yaml` and `configs/validacion.yaml`.

**In four sentences.** The chain structure → geometry → simulated image → comparison runs end to end with all
parameters in `configs/`. In simulation-vs-simulation tests it recovers the side group in part (82 % with another tip,
49–64 % with another conformation; chance 10 %), and its probabilities are not calibrated when the conformation changes.
On the measured image of molecule 4 it **cannot assign the group at the studied site**: the three smallest groups tie.
The Δf(z) point spectra rank the article's structure ahead of 18 decoys, although the simulator falls short on
long-range attraction.

**What came after this notebook** (in the slides and in notebook 03): known molecules measured with the same instrument
(TOAT, H₂Pc), atom-by-atom comparison with the DFT density, DFT electrostatics, the full-density model and the machine
learning classifier. None of them changes the answer for molecule 4: a distribution, not a single group.

Oscillation amplitude: 50–70 pm according to the organisers (BNL). ppafm uses **peak-to-peak** amplitude; if those
values are zero-to-peak (usual, not confirmed), they equal 1.0–1.4 Å in ppafm, and the sections use 1.25 Å, the closest
simulated value.
'''),
    code(SETUP + '''
VAL = yaml.safe_load(open(ROOT / "configs/validacion.yaml"))
GROUPS = VAL["biblioteca_R"]
C, G = plots.ACCENT, plots.MUTED'''),
    md('''
## 1. Does the simulator give images with recognisable rings?

Coronene and perylene, planar and of known structure. For each tip lateral stiffness, charge and amplitude we count in
how many height windows the ring detector recovers **all** rings of both molecules with no false ones, **on the
simulated image**. This is an internal consistency test: it was not compared with measured images of these molecules.

Reading: with 0.5 N/m there are 5–6 windows; with 0.25 N/m, 0–3. The 2.0 Å column is truncated by the top of the
simulated stack and is a lower bound. No stiffness above 0.5 was tried.
'''),
    code('''
t = pd.read_csv(T / "p2_cordura_simulador.csv")
t["perfect"] = (t.recuperados == t.anillos_reales) & (t.falsos == 0)
both = t.groupby(["klat_N_m", "carga_e", "amplitud_A", "z_sonda_min_A"]).perfect.all().reset_index()
(both.groupby(["klat_N_m", "carga_e", "amplitud_A"]).perfect.sum().unstack("amplitud_A")
     .rename_axis(index=["stiffness (N/m)", "charge (e)"], columns="amplitude (Å)"))'''),
    md('''
## 2. Does the comparison with the measured image tell the article's structure from other molecules?

The structure the article proposes for molecule 4 (with R = H) against 18 decoys, including its own skeleton without
–COOH and an isomer of the same formula. Local metric: shape correlation (ZNCC) on filtered images, inside the molecule.

Reading: the pre-set criterion (beat 15 of 18) is met, but **the margin over the best unrelated decoy is not
distinguishable from zero**, and the rank depends on amplitude: with the instrument's (1.25 Å peak-to-peak in ppafm) the
molecule is 2nd of 19, behind its own skeleton without –COOH. The criterion assumes the structure is right; it does not
prove it.
'''),
    code('''
s = pd.read_csv(T / "p2_senuelos_v2.csv")
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, (a, g) in zip(axs, s.groupby("amplitud_A")):
    m = g.groupby("candidato").zncc_local.max().sort_values()
    col = [C if k == "mol4_R_H" else ("#9db7d5" if k == "mol4_sin_COOH" else "#d1d5db") for k in m.index]
    ax.barh(range(len(m)), m.values, color=col, height=0.75)
    rank = int((m > m["mol4_R_H"]).sum()) + 1
    ax.set_title(f"amplitude {a:g} Å · molecule 4 ranks {rank} of {len(m)}")
    ax.set_yticks([]); ax.set_xlabel("local ZNCC"); ax.set_xlim(0.2, 0.45); ax.grid(axis="y", visible=False)
axs[0].set_ylabel("19 candidates, sorted")
fig.suptitle("Blue: molecule 4 (R = H). Light blue: its skeleton without –COOH. Grey: the other 17 decoys.", fontsize=8, color=G);'''),
    md('''
## 3. How much signal is there to tell two groups apart at the site?

Ten variants of molecule 4 that differ only in the group at the studied site (terminal benzene ring), all with the same
enantiomer. RMS difference between their simulated images in a 9 Å crop, at the slice where it is largest.

Reading: at 1.25 Å amplitude the most similar pair differs by 0.6 Hz, a bit more than twice the noise per pixel
(0.25 Hz). At 2.0 Å four pairs are below 0.5 Hz. These are simulations with one conformer per group: an upper bound on
what can be distinguished.
'''),
    code('''
p = pd.read_csv(T / "p2_variantes_v3_pares.csv")
p = p[p.amplitud_A == 1.25].groupby(["R1", "R2"]).rms_max_Hz.min()
M = pd.DataFrame(np.nan, index=GROUPS, columns=GROUPS)
for (a, b), v in p.items():
    M.loc[a, b] = M.loc[b, a] = v
fig, ax = plt.subplots(figsize=(4.9, 4.2))
im = ax.imshow(np.ma.masked_invalid(M.values), cmap=plots.SEQ, vmin=0)
ax.set_xticks(range(10), GROUPS, rotation=45, ha="right"); ax.set_yticks(range(10), GROUPS); ax.grid(False)
for i in range(10):
    for j in range(10):
        if i != j:
            ax.text(j, i, f"{M.values[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="white" if M.values[i, j] > 1.6 else plots.INK)
cb = fig.colorbar(im, ax=ax, fraction=0.046); cb.outline.set_visible(False)
ax.set_title("RMS difference between variants (Hz), amplitude 1.25 Å; noise = 0.25 Hz");'''),
    md('''
## 4. Blind synthetic test

200 evaluation cases per condition. In each one, face, amplitude, height, offset and drift are drawn at random, and
realistic noise is added. The conditions differ in what generates the "experiment":

- **same simulation**: the one the method uses. It is tautological and only measures robustness to the drawn noise
  and drift;
- **charged tip** and **soft tip**: a different tip from the method's;
- **other conformation**: same enantiomer, conformer generated independently.

Error bars are 95 % bootstrap intervals over the 10 groups. The grey line is the accuracy of always answering the most
frequent class.
'''),
    code('''
r = pd.read_csv(T / "p3_recuperacion_v3_resumen.csv")
names = {"V0_misma_punta": "same\\nsimulation", "V1_punta_cargada": "charged\\ntip", "V1_punta_blanda": "soft\\ntip", "V1_otra_conformacion": "other\\nconformation"}
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
for ax, (k, tit) in zip(axs, [("top1", "right group"), ("atomo_unido", "right attached atom (C, N, O, S)"), ("grupos_gruesos", "right coarse class")]):
    x = np.arange(len(r))
    ax.errorbar(x, r[k], yerr=[r[k] - r[k + "_ic_inf"], r[k + "_ic_sup"] - r[k]], fmt="o", color=C, capsize=3, lw=1.5)
    ax.axhline(r[k + "_mayoritaria"].iloc[0], color=G, lw=1, ls="--")
    ax.set_xticks(x, [names[c] for c in r.condicion], fontsize=7); ax.set_ylim(0, 1.05); ax.set_title(tit); ax.grid(axis="x", visible=False)
axs[0].set_ylabel("accuracy");
(r[["condicion", "top1", "atomo_unido", "sensibilidad_H", "especificidad_H", "brier", "ece"]]
  .assign(condicion=lambda d: d.condicion.map(names).str.replace("\\n", " "))
  .rename(columns={"condicion": "condition", "top1": "right group", "atomo_unido": "right attached atom",
                   "sensibilidad_H": "sensitivity H", "especificidad_H": "specificity H", "ece": "ECE"}).round(3))'''),
    md('''
Confusion matrix with another conformation (rows: true group; columns: assigned group; 20 cases per row). SH, CHO and
OCH₃ are no longer recognised. The calibration error (ECE 0.33) exceeds the 0.15 threshold: **the probabilities are not
reliable when the conformation is unknown.**
'''),
    code('''
cf = pd.read_csv(T / "p3_recuperacion_v3_confusion.csv")
cf[cf.condicion == "V1_otra_conformacion"].drop(columns="condicion").set_index("verdad").rename_axis("true group")'''),
    md('''
## 5. The site on the measured image

The molecule with R = H is placed on the measured stack; that placement is applied to the ten variants, each with its
own height fit (±0.5 Å), and compared with the data in the crop around the site. No probabilities are given, because of
section 4.

Reading: H, NH₂ and OH are within 0.011 of each other on both faces (except with a charged tip, where NH₂ drops on the
"up" face). On the "down" face, SH, CN and CHO do not separate from H either. CH₃, OCH₃ and COOH sit somewhat lower,
CH₃ by less than two standard errors. Ethyl separates clearly only on the "down" face, where it points to the tip;
only one orientation was tried.
'''),
    code('''
# Figure with error bars: scripts/fig_sitio_M4.py (difference from R = H, mean ± sd over 11 slices)
display(Image(filename=str(F / "nb02_sitio_M4_en.png"), width=950))
(pd.read_csv(T / "p4_aplicacion_M4_sitio_dif_vs_H.csv").query("amplitud_A == 1.25")
   .replace({"cara": {"arriba": "up", "abajo": "down"}})
   .pivot_table(index="grupo", columns="cara", values=["dif_media", "dif_sd", "cortes_a_favor"])
   .rename(columns={"dif_media": "mean diff. vs H", "dif_sd": "sd", "cortes_a_favor": "slices in favour"})
   .rename_axis(index="group", columns=[None, "face"]).reindex(GROUPS[1:]).round(3))'''),
    md('''
## 6. Δf(z) point spectra: calibration, heights and decoys

The 7 Δf(z) curves measured on molecule 4 (scan 748) take a minute each, free of the hours-long drift of the stacks.
They are used in three ways, each with its criterion fixed before running.

**P1b, calibration: not met.** The simulator reproduces the repulsive part but not the attraction: between 2 and 4 Å
the measurement is 3.5–3.9 times the simulation. The best residual (3.12 Hz) exceeds the 2.75 Hz threshold (twice the
hysteresis between the approach and retract ramps).

**P2d, decoys against the curves: met with the residual.** With the instrument's amplitude (1.25 Å peak-to-peak), the
article's structure ranks 1st of 19 by the Δf(z) residual, and stays 1st in 99.6 % of resamplings of the curves and
when any one is removed. Second is the same molecule without COOH: the result supports the skeleton and says nothing
about the carboxyl group. The height correlation is not robust (1st in 26 % of resamplings).
'''),
    code('''
display(Image(filename=str(F / "respaldo_curvas_en.png"), width=900))
display(pd.read_csv(T / "p9_senuelos_curvas_remuestreo.csv", index_col=0)
          .rename(index={"frac_primero": "fraction ranked 1st", "frac_entre_los_primeros": "fraction among the top"},
                  columns={"rms_Hz": "by residual", "r_alturas": "by height correlation"}).round(3))
(pd.read_csv(T / "p9_senuelos_curvas_resumen.csv").head(8)
   .rename(columns={"candidato": "candidate", "rms_Hz": "residual (Hz)", "r_alturas": "height r",
                    "rango_rms": "rank by residual", "rango_r": "rank by r"}).round(3))'''),
    md('''
**P2b, relative well heights.** For one of the two orientations of the molecule ("down"), the measured heights follow
the DFT density surface (r = 0.93) and ppafm (r = 0.88), but almost all of the agreement comes from one point. Weak
support, not validation. (The Spanish notebook also shows a Laplacian-of-density figure; it is illustrative only and
is left out here.)
'''),
    code('''
r = pd.read_csv(T / "p9_isodensidad_resumen.csv")
(r[r.isovalor_ua == 0.001][["cara", "par", "n", "r", "r_ic95_inf", "r_ic95_sup", "spearman", "rms_dif_A", "r_quitando_uno_min"]]
   .replace({"cara": {"arriba": "up", "abajo": "down"},
             "par": {"medida–densidad": "measured–density", "medida–ppafm": "measured–ppafm", "densidad–ppafm": "density–ppafm"}})
   .rename(columns={"cara": "face", "par": "pair", "r_ic95_inf": "r 95% low", "r_ic95_sup": "r 95% high",
                    "rms_dif_A": "rms diff. (Å)", "r_quitando_uno_min": "r leave-one-out min"}).round(2))'''),
    md('''
## 7. Validation with a known molecule: PTCDA

Δf image at one height of PTCDA on Ag(111) (organisers' data), against 24 candidates: PTCDA, four molecules of its
family and the 19 decoys of molecule 4. Same method and search as in section 2.

Reading: PTCDA ranks 3rd of 24 and meets the pre-set criterion (top 3). But first is perylene, its skeleton without the
two anhydride groups, 0.030 higher (decoy `s01` is also perylene). There is no noise estimate for that difference. The
method recognises the skeleton but has not shown it can tell the functional groups from their absence. The measured
image is not symmetric, which points to an adsorbed geometry different from the planar gas-phase one.
'''),
    code('''
display(Image(filename=str(F / "respaldo_ptcda_en.png"), width=950))
(pd.read_csv(T / "p10_validacion_ptcda_resumen.csv", index_col=0).head(8).rename_axis("candidate")
   .rename(columns={"zncc_local_max": "local ZNCC, best", "zncc_local_A_instrumento": "local ZNCC, instrument amplitude",
                    "familia_PTCDA": "PTCDA family", "puesto_zncc_local_max": "rank (best)",
                    "puesto_zncc_local_A_instrumento": "rank (instrument amplitude)"}).round(3))'''),
    md('''
## 8. What can be claimed

**Yes**
- The workflow runs end to end, with parameters in `configs/` and tests with a known answer.
- On simulated images of two planar molecules, the detector recovers all rings, better with 0.5 N/m lateral stiffness.
- In simulation, the difference between two groups at the site exceeds the noise for almost every pair.
- With the point spectra, the article's structure ranks ahead of 18 decoys, without being distinguished from the same
  molecule without COOH.
- With a known molecule (PTCDA), the method puts its skeleton in the top 3 of 24, although perylene (without the
  anhydrides) scores slightly higher.
- On the measured image, H, NH₂ and OH rank ahead of CH₃, OCH₃ and COOH in every combination tried, by hundredths.

**No**
- Assign the group at the site, its attached atom, or whether there is a substituent, on the measured image.
- Give probabilities: the synthetic calibration breaks when the conformation changes.
- Say the image confirms the article's structure: with the image, the margin over other molecules is not
  distinguishable from zero.
- Say the simulator reproduces the measurements: it lacks long-range attraction.
- Rule out ethyl: only one orientation was tried and the result depends on the face.

**What would change it**, and what happened afterwards (see the slides):
1. Adsorbed geometries on the metal instead of planar gas phase. *Not done.* Known molecules measured with the same
   instrument (H₂Pc, TOAT) were checked later: the true structure ranks first, but O vs NH and N vs CH are not separated.
2. Several conformers per group as templates. *Done for the tip/conformer study and the classifier (notebook 03).*
3. Point spectra on the site itself, or a stack with less drift. *Needs new measurements.*
4. Electrostatics from the DFT potential, to separate N from O. *Done*, and with the full-density model all pairs
   separate in simulation; on the measured stack H and OH still tie.

Limits of everything above: gas-phase geometry without substrate, one conformer per group, one molecule.
'''),
]

# ---------------------------------------------------------------- 03
NB03 = [
    md('''
# Machine learning at the site of molecule 4

**TipAware · Challenge 1.4 · can a classifier trained on simulations recognise the side group, and does it beat template matching
when the tip changes?**

Code: `scripts/p21_ml_sitio.py` · parameters and acceptance criteria: `configs/ml.yaml` (criteria fixed before running;
the plan was committed before any result existed). This notebook does not train anything: it reads the tables the
script wrote to `results/tables/p21_ml_*.csv`. Training needs the simulated stacks (several GB), which are not
redistributed.

**Answer in four sentences.** The classifier recognises the group well when the test images come from a simulator it
has seen, but on a tip or conformer it has never seen it is less accurate than matching against the right simulation
(exact group, charged tip: 0.49 vs 0.83). Its probabilities for the exact group are better calibrated than those of
template matching. It ranks the true atom first on two known molecules measured with the same instrument. Because it
failed the pre-set rule "beat template matching out of domain", **it gives no probabilities for molecule 4**; its output
is shown below, labelled as not reportable.
'''),
    code(SETUP + '''
ML = yaml.safe_load(open(ROOT / "configs/ml.yaml"))
tab = lambda name: pd.read_csv(T / f"p21_ml_{name}.csv")
DOMAINS = {"D0": "method's tip", "D1": "charged tip", "D2": "soft tip", "D3": "other conformers",
           "D4": "full density + DFT electrostatics", "D4b": "full density, no electrostatics"}
LEVELS = {"N1": "N1 presence", "N2": "N2 shape", "N3": "N3 attached atom", "N4": "N4 exact group"}'''),
    md('''
## 1. Design

**Data.** For each of the 10 candidate groups at the site (H, CH₃, C₂H₅, NH₂, OH, SH, CHO, COOH, OCH₃, CN), ppafm
simulated stacks of molecule 4 with four different simulators, called *domains*: the method's tip (D0), a charged tip
(D1), a softer tip (D2) and independently generated conformers (D3). Two more, with the full-density model (D4, D4b),
are used for testing only. Each simulated stack is rotated into the pose of the real measurement and cropped around
the site, so synthetic and measured images share orientation, pixel size and scan axis; drift, offset and noise
correlated along the scan line (0.25 Hz, as measured) are added.

**Cases.** 30 training and 20 test cases per group and domain, with disjoint seeds: 1200 training cases over the four
domains (900 when one is left out).

**Features.** F1: how well each group's template fits, slice by slice (the same quantity template matching uses,
centred across groups); F2: the aligned appearance of the crop, compressed by PCA (30 components); F3: a few
interpretable values at the site, used by the decision tree.

**Models.** Logistic regression on F1 or F1+F2 with four regularisation strengths, and gradient boosting on F1. The
model was chosen by out-of-domain log-loss in an internal validation that leaves out each training domain in turn;
the temperature (probability scaling) was fitted on those same out-of-domain predictions.

**Hierarchy.** The same predictions are scored at four levels: N1 is there a substituent (H vs the rest); N2 shape
(absent, bulky, polar planar); N3 the attached atom (none, C, N, O, S); N4 the exact group.

**Validation.** Leave a whole domain out: train on the other domains, test on D1, D2 or D3. This measures what matters
for real data, where the tip is unknown. A random split would test on images from a simulator the model has already
seen. Baselines on the same cases: template matching (ZNCC) with D0 templates, and with templates from all training
domains.
'''),
    code('''
cfg = pd.DataFrame([(k, DOMAINS[k], v.get("solo_prueba", False)) for k, v in ML["dominios"].items()],
                   columns=["domain", "simulator", "test only"])
display(cfg)
(tab("seleccion").rename(columns={"dominios_entrenamiento": "training domains", "modelo": "model",
                                  "logloss_fuera_de_dominio": "out-of-domain log-loss", "elegido": "chosen"})
   .sort_values(["training domains", "out-of-domain log-loss"]).groupby("training domains").head(3).round(3))'''),
    md('''
## 2. Main result: out of domain, the classifier loses to template matching

Balanced accuracy (mean of per-class accuracies, so a majority class cannot inflate it), with 95 % intervals from a
two-stage bootstrap: groups resampled within each class (for N4, across all groups), then cases within each group.
'''),
    code('''
display(Image(filename=str(F / "ml_en.png"), width=950))
m = tab("metricas")
m = m[m.nivel.isin(LEVELS)]
m["balanced accuracy"] = m.apply(lambda r: f"{r.exactitud_balanceada:.2f}" + (f" [{r.exactitud_balanceada_ic_inf:.2f}–{r.exactitud_balanceada_ic_sup:.2f}]" if r.metodo == "ML" or r.metodo == "ZNCC_D0" else ""), axis=1)
(m.assign(level=m.nivel.map(LEVELS), test=m.dominio_prueba.map(lambda d: f"{d} {DOMAINS[d]}"))
  .pivot_table(index=["level", "test"], columns="metodo", values="balanced accuracy", aggfunc="first")
  .rename(columns={"ML": "classifier", "ZNCC_D0": "ZNCC, D0 templates", "ZNCC_multidominio": "ZNCC, multidomain"}))'''),
    md('''
Paired differences (classifier minus baseline, same bootstrap replicates). An interval that excludes 0 is a clear
difference. At N1 (presence) the classifier beats both baselines on the soft tip (D2) and ZNCC with D0 templates on
the charged tip (D1). The pre-set criterion C1 was judged on D1 and D3 against the best baseline, and there it is no
better at any level: at N1 it ties multidomain ZNCC, and at N2–N4 it is level or worse.
'''),
    code('''
d = tab("diferencias")
(d.assign(level=d.nivel.map(LEVELS))
  .assign(**{"difference [95 % CI]": lambda x: x.apply(lambda r: f"{r.diferencia:+.2f} [{r.ic_inf:+.2f}, {r.ic_sup:+.2f}]", axis=1)})
  .pivot_table(index=["level", "dominio_prueba"], columns="frente_a", values="difference [95 % CI]", aggfunc="first")
  .rename_axis(index=["level", "test domain"], columns="classifier minus"))'''),
    md('''
## 3. Calibration: where the classifier is better

ECE (expected calibration error): the average gap between the probability a method gives and how often it is right.
At the exact-group level the classifier is better calibrated than ZNCC in every test domain. The criterion fixed
before running was ECE ≤ 0.15 in the criterion domains (D1 and D3); it is met at N1–N3 and missed at N4 by a hair in
D1 (0.154).
'''),
    code('''
(m.assign(level=m.nivel.map(LEVELS))
  .pivot_table(index=["level", "dominio_prueba"], columns="metodo", values="ece")
  .rename(columns={"ML": "classifier", "ZNCC_D0": "ZNCC, D0", "ZNCC_multidominio": "ZNCC, multidomain"})
  .rename_axis(index=["level", "test domain"], columns="ECE").round(3))'''),
    md('''
## 4. Seen vs unseen domain (added after the pre-registered analysis)

To check that the gap is not just domain shift, both methods were also scored on test cases from a domain they had
seen (templates or training data from that same simulator). Template matching with the right templates gets the exact
group almost always; the classifier does not reach it either. This comparison was not in the pre-registered plan and
is reported as such.
'''),
    code('''
v = tab("visto_frente_no_visto")
(v[v.nivel == "N4"].assign(cell=lambda x: x.apply(lambda r: f"{r.exactitud_balanceada:.2f} [{r.exactitud_balanceada_ic_inf:.2f}–{r.exactitud_balanceada_ic_sup:.2f}]", axis=1))
   .pivot_table(index=["dominio", "condicion"], columns="metodo", values="cell", aggfunc="first")
   .rename(index={"visto": "seen", "no visto": "unseen", "no_visto": "unseen"})
   .rename(columns={"ML": "classifier", "ZNCC_D0": "ZNCC, D0", "ZNCC_multidominio": "ZNCC, multidomain"})
   .rename_axis(index=["domain", "condition"], columns="N4 exact group"))'''),
    md('''
## 5. Which groups are confused

Confusion matrices for the exact group (rows: true group; columns: predicted; 20 cases per row), and pairwise
accuracy for the pairs that matter at the site. OH vs NH₂ is the hard pair: with other conformers (D3) the classifier
separates them in 0.625 of cases, template matching in 0.85.
'''),
    code('''
cf = tab("confusion")
for dmn, g in cf.groupby("dominio_prueba"):
    print(f"{dmn} ({DOMAINS[dmn]})")
    display(g.drop(columns="dominio_prueba").set_index("verdad").rename_axis("true group"))
(tab("parejas").rename(columns={"dominio_prueba": "test domain", "metodo": "method", "OH_NH2": "OH/NH2", "OH_SH": "OH/SH",
                                "NH2_SH": "NH2/SH", "H_OH": "H/OH", "H_NH2": "H/NH2"})
   .replace({"method": {"ML": "classifier", "ZNCC_D0": "ZNCC, D0", "ZNCC_multidominio": "ZNCC, multidomain"}}))'''),
    md('''
## 6. An interpretable model: a depth-3 decision tree

A tree with explicit thresholds on the interpretable features (F3 plus template fits). It reaches balanced accuracy
1.00 / 1.00 / 0.93 at N1 and 0.84 / 0.87 / 0.79 at N2 (D1 / D2 / D3). Its first split is the relative fit of the H
template: the main question it asks is "does the image look like no substituent?".
'''),
    code('''
display(tab("arbol").rename(columns={"nivel": "level", "dominio_prueba": "test domain", "exactitud_balanceada": "balanced accuracy",
                                    "azar_balanceado": "chance"}).round(3))
rules = open(T / "p21_ml_arbol_reglas.txt").read()[:2500]
for a, b in [("ausente", "absent"), ("sustituyente", "substituent"), ("voluminoso", "bulky"), ("polar_plano", "polar_planar"),
             ("ajuste_rel_", "rel_template_fit_"), ("_centro_", "_centre_"), ("df_centre", "df_centre")]:
    rules = rules.replace(a, b)
print(rules)'''),
    md('''
## 7. Known molecules measured with the same instrument

The pre-set "known molecules" gate: retrain the same pipeline with the candidate atoms of two molecules of known
structure (TOAT and H₂Pc on Au(111)), and require the true atom to rank first in most face × amplitude combinations.

It passes: the true atom is first in 6/6 combinations for both. Caveat: the six crops of each molecule are almost the
same image (the site falls on the same pixel in every pose), so in effect this is one test per molecule.
'''),
    code('''
k = tab("conocidas")
(k.replace(regex={r"_verdad$": " (true)"})[["molecula", "cara", "amplitud_A", "verdad", "primera_ML", "p_verdad_ML", "rango_verdad_ML", "primera_ZNCC"]]
   .replace({"cara": {"arriba": "up", "abajo": "down"}})
   .rename(columns={"molecula": "molecule", "cara": "face", "amplitud_A": "amplitude (Å)", "verdad": "true atom",
                    "primera_ML": "classifier 1st", "p_verdad_ML": "p(true)", "rango_verdad_ML": "rank of true",
                    "primera_ZNCC": "ZNCC 1st"}).round(3))'''),
    md('''
## 8. Molecule 4: the four criteria, and the output we do not report

Fixed before running (`configs/ml.yaml`, `criterios`), all four had to hold at a level for the classifier's
probabilities for molecule 4 to be reported at that level:

- **C1** beat the best ZNCC baseline out of domain (D1 and D3), on the same cases;
- **C2** ECE ≤ 0.15;
- **C3** pass the known-molecules gate (section 7);
- **C4** molecule 4 is in distribution: Mahalanobis distance of its features below the 99th percentile of the test
  cases, in most of the 6 crops.
'''),
    code('''
crit = tab("criterios_M4").rename(columns={"nivel": "level", "C1_supera_ZNCC": "C1 beats ZNCC", "C2_ece": "C2 ECE ≤ 0.15",
                                          "C3_conocidas": "C3 known molecules", "C4_dentro_distribucion": "C4 in distribution",
                                          "reportable": "reportable"})
display(crit.assign(level=crit.level.map(LEVELS)))
o = tab("M4_recortes")
display(o[["cara", "amplitud_A", "mahalanobis", "umbral_p99"]].replace({"cara": {"arriba": "up", "abajo": "down"}})
         .rename(columns={"cara": "face", "amplitud_A": "amplitude (Å)", "umbral_p99": "99th percentile threshold"}))'''),
    md('''
C1 fails at every level, so **there are no classifier probabilities for molecule 4**. Reporting them anyway, after
fixing a rule that excludes them, would be choosing the result by convenience. For transparency, the output is below,
**not reportable**: it favours NH₂ (0.43), then H (0.24) and OH (0.16). It is the most NH₂-leaning of all our methods,
which is one more reason not to trust it: the physics-based comparison with the best model puts H first and OH within
the spread.
'''),
    code('''
out = tab("M4")
(out[out.nivel == "N4"].sort_values("p_media", ascending=False)
   .rename(columns={"clase": "group", "p_media": "p (mean over 6 crops)", "p_min": "min", "p_max": "max", "reportable": "reportable"})
   .drop(columns="nivel").round(3))'''),
    md('''
## 9. Quantum descriptors: validated, but not predictable from the image

A second head tried to predict physical descriptors of the group (height above the ring, number of heavy atoms, reach,
and QTAIM descriptors of the C–R bond from the GFN2-xTB wavefunction) for a group never seen in training.

- The xTB QTAIM descriptors were first validated against ωB97X-D4: 233 of 240 bond critical points matched, Spearman
  0.987 (ρ) and 0.986 (∇²ρ).
- With a group never seen, no descriptor is measurable by the pre-set rule (Spearman ≥ 0.7, permutation p < 0.05):
  Spearman ranges from −0.53 to 0.45.
- Electronic descriptors after removing geometry: no significant partial correlation (largest positive 0.18, p = 0.30).
- Pipeline check (seen groups, unseen tip): the substituent height is predicted with per-case Pearson 0.90 (D1), 0.89
  (D2) and 0.63 (D3). The machinery works; what does not transfer is the extrapolation to a new group.
'''),
    code('''
display(Image(filename=str(F / "ml_descriptores_en.png"), width=900))
DESC = {"h_max_A": "height above ring (Å)", "n_pesados": "heavy atoms", "alcance_A": "reach (Å)", "q_R_xtb_e": "charge of R (xTB, e)",
        "wbo_CR_xtb": "C–R bond order (xTB)", "rho_bcp_CR_xtb": "ρ at C–R BCP (xTB)", "lap_bcp_CR_xtb": "∇²ρ at C–R BCP (xTB)"}
display(tab("descriptores_medibles").replace({"descriptor": DESC}).rename(columns={"dominio_prueba": "test domain", "p_perm": "permutation p", "medible": "measurable"}).round(3))
display(tab("descriptores_parcial").replace({"descriptor": DESC}).rename(columns={"dominio_prueba": "test domain", "spearman_parcial_dada_geometria": "partial Spearman given geometry",
                                                  "p_perm": "permutation p"}).round(3))
tab("descriptores_comprobacion").replace({"descriptor": DESC}).rename(columns={"dominio_prueba": "test domain", "pearson_por_caso_grupos_vistos": "per-case Pearson, seen groups"}).round(3)'''),
    md('''
## 10. Hypotheses we set out to test, and what happened

The plan stated hypotheses with refutation thresholds before running. The central one: at the working height, Δf at
the site is set by the density envelope of the substituent (shape, size, height above the plane), and the element
enters only through electrostatics, whose sign and size depend on the uncalibrated tip charge. It **does not hold**:

- **P1, levels** (with an unseen tip or conformer, presence and shape hold, but attached atom and exact group fall
  towards chance among the polar planar groups; refuted if OH/NH₂ pairwise accuracy ≥ 0.65 in D1 and D3): refuted for
  ZNCC (1.00 / 0.85) and borderline for the classifier (0.90 / 0.625).
- **P3, physics** (trained with simple physics and tested on the full-density model with DFT electrostatics, D4 with 4
  groups, it keeps presence and shape but fails the exact group; refuted if exact-group accuracy on D4 ≥ 0.65):
  refuted, 0.80 for the classifier and 0.84 for ZNCC, with chance at 0.25.
- **P4, real data** (on TOAT and H₂Pc it gets shape differences right but not element differences; refuted if it
  separates C=O from C=NH in most combinations): refuted by its criterion, with the caveat of one image per molecule
  and probabilities not calibrated on real data.

(P2, on the descriptors, is in section 9.)
'''),
    code('''
(tab("parejas").query("metodo != 'ZNCC_multidominio'")[["dominio_prueba", "metodo", "OH_NH2"]]
   .replace({"metodo": {"ML": "classifier", "ZNCC_D0": "ZNCC, D0"}})
   .pivot(index="dominio_prueba", columns="metodo", values="OH_NH2").rename_axis(index="test domain", columns="P1: OH/NH2 pairwise accuracy"))'''),
    md('''
## 11. Conclusion

- A classifier trained on simulated images **does not beat** comparing with the right simulation, neither on an unseen
  tip nor on a seen one. Both methods lose accuracy when the tip or conformer changes, and the learned one loses more.
- Its probabilities are **better calibrated** at the exact-group level, and it passes the known-molecules gate.
- What limits the answer for molecule 4 is the mismatch between the simulation and the real tip, not the decision rule.
- Where learning could help is in **estimating the tip itself**: inferring its parameters from a known molecule
  measured with the same tip, then simulating the candidates with that tip.
'''),
]


def build(cells, name, run=True):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (afm)", "language": "python", "name": "python3"}
    if run:
        ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT)}})
    nbf.write(nb, OUT / name)
    print("escrito", OUT / name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pedidos = sys.argv[1:] or ["01", "02", "03"]
    todos = {"01": (NB01, "01_stacks_and_height_map.ipynb"), "02": (NB02, "02_method_and_results_molecule4.ipynb"),
             "03": (NB03, "03_machine_learning.ipynb")}
    for k in pedidos:
        build(*todos[k])

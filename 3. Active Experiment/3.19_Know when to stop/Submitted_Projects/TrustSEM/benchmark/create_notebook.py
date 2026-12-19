# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Generates archive/notebook_16dec/TrustSEM.ipynb (without outputs). Run it with run_notebook.py to embed the outputs."""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
celdas = []


def md(t):
    celdas.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})


def code(t):
    celdas.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": t.strip("\n").splitlines(True)})


md("""
# TrustSEM: knowing when to stop in carbide-fraction measurement
**Machine Learning for Microscopy Hackathon 3 · Challenge 3.19** · code: https://github.com/IEQ369/TrustSEM

*Question.* How much of a high-chromium cast-iron micrograph is eutectic carbide, and can the system tell by itself when to
accept its measurement, buy a second (about 25x more expensive) view, or abstain?

*How to run.* Run all cells top to bottom (about 6 minutes). Set `RERUN = False` below to load the saved held-out predictions
instead of recomputing them. Everything marked **exploratory** looked at reference masks and is not a result.
""")
code("""
import importlib, importlib.util, os, subprocess, sys, zipfile
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "benchmark").is_dir())
os.chdir(ROOT)
STARTER = ROOT / "repos/michack3-reliable-sem"
PAQUETES = {"numpy": "numpy", "scipy": "scipy", "sklearn": "scikit-learn", "PIL": "pillow", "openpyxl": "openpyxl", "matplotlib": "matplotlib"}
faltan = [p for m, p in PAQUETES.items() if importlib.util.find_spec(m) is None]
if faltan:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *faltan])
if not STARTER.exists():   # official starter (harness dependency): https://github.com/DL4EM/michack3-reliable-sem
    subprocess.check_call(["git", "clone", "-q", "https://github.com/DL4EM/michack3-reliable-sem", str(STARTER)])
DATA = STARTER / "data/processed"
if not (DATA / "index.json").exists():   # 48 images + 12 masks shipped with this repository (CC BY 4.0)
    z = next(p for p in (ROOT / "data/processed_data.zip", ROOT / "archive/team/processed_data.zip") if p.exists())
    zipfile.ZipFile(z).extractall(STARTER / "data")
sys.path[:0] = [str(STARTER / "src"), str(ROOT / "benchmark"), str(ROOT / "benchmark/candidates")]
os.environ["EXTRA"] = "0"
RERUN = True
print("root:", ROOT, "| data ok:", (DATA / "index.json").exists())
""")
md("""
## 1. Data and acquisition conditions
12 regions (3 specimens x 2 fields x 2 etchants, Overview and Detail), each imaged with SE and BSE at a cheap dwell (0.3 or 0.5 us)
and an expensive one (10 us). Reference masks are approximate. Cost is a proxy (dwell x pixels), not measured time or dose.
**Only 3 specimens**: results are descriptive, not statistically conclusive.
""")
code("""
import numpy as np, matplotlib.pyplot as plt, harness
ds = harness.Dataset(DATA)
print(f"{'region':30s} {'true %':>7s} {'cheap dwell':>12s} {'cost cheap':>11s} {'cost expensive':>15s}")
for r in ds.regions:
    cheap, dear = r["views"]["bse_low"]["dwell_s"], r["views"]["bse_high"]["dwell_s"]
    px = r["crop_yxhw"][2] * r["crop_yxhw"][3]
    print(f"{r['roi']:30s} {100 * np.asarray(ds.label(r['roi'])).mean():7.1f} {cheap * 1e6:10.1f}us {cheap * 1e6 * px:11,.0f} {dear * 1e6 * px:15,.0f}")
fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
for a, roi in zip(ax, ["AsCast_Overview_Nital", "Q980_0h_WC_Overview_Nital", "Q980_9h_AC_Overview_Nital"]):
    a.imshow(ds.image(roi, "bse_low"), cmap="gray"); a.contour(np.asarray(ds.label(roi)), levels=[0.5], colors="red", linewidths=0.6)
    a.set_title(roi.replace("_", " "), fontsize=9); a.axis("off")
fig.suptitle("BSE cheap view with the reference carbide mask (red)"); plt.tight_layout(); plt.show()
""")
md("""
## 2. Method B: a pixel random forest on the cheap BSE view
Each pixel is described by 14 multiscale features (grey level, smoothed levels, gradients, curvature, local variance, local range). Each
feature is replaced by its rank **inside its own image** so brightness and contrast shifts between specimens matter less. A 120-tree forest
(depth 16, min leaf 30, balanced classes, 8000 training pixels per image, seed 12345) gives a carbide probability per pixel; the fraction is the
share of pixels above 0.5. The forest also gives an ambiguity value (mean of 4p(1-p)) used as a risk score. **Frozen method.**
""")
code("""
import inspect, claude_code_r2 as b
print(inspect.getsource(b._rasgos))
""")
md("""
## 3. Held-out evaluation and the five starter controls
Leave one specimen out: train on two, test on the third (run once during the project; the frozen method is **re-run here only to reproduce it**).
It is **not independent**: development had already rotated all three specimens. The controls (training mean, always cheap, always expensive,
equal-budget random upgrades, learned quality gate) come from the official starter.
""")
code("""
import csv, mimo_nosup_v2 as nosup
SAVED = ROOT / "benchmark/results"
def run(cls, view="bse_low"):
    b.VISTA = view
    rows, ctrl = harness.evaluar(cls, ds, interno=False)
    return rows, ctrl
def cargar(p):
    return [dict(r, fraction=float(r["fraction"]), verdad=float(r["verdad"]), error_pp=float(r["error_pp"]), risk=float(r["risk"])) for r in csv.DictReader(open(p))]
if RERUN:
    low, ctrl = run(b.Metodo); high, _ = run(b.Metodo, "bse_high"); gmm, _ = run(nosup.Metodo)
else:
    low, high = cargar(SAVED / "externo_B_baja/filas.csv"), cargar(SAVED / "externo_B_alta/filas.csv"); gmm, ctrl = None, None
def por_especimen(rows):
    return {s: float(np.mean([r["error_pp"] for r in rows if r["specimen"] == s])) for s in ("AsCast", "Q980_0h_WC", "Q980_9h_AC")}
print(f"{'method':38s} {'AsCast':>7s} {'Q980_0h':>8s} {'Q980_9h':>8s} {'mean':>7s} {'cost/region':>12s}")
const = {s: None for s in ("AsCast", "Q980_0h_WC", "Q980_9h_AC")}
tabla = SAVED / "reproduccion/comparadores.md"
for nombre, rows in (("Our forest, cheap view (primary)", low), ("Our forest, expensive view", high), ("Unsupervised clustering (secondary)", gmm)):
    if rows is None: continue
    e = por_especimen(rows); print(f"{nombre:38s} {e['AsCast']:7.2f} {e['Q980_0h_WC']:8.2f} {e['Q980_9h_AC']:8.2f} {np.mean(list(e.values())):7.2f} {np.mean([r['cost'] for r in rows]):12,.0f}")
if ctrl: print(f"{'Constant (training mean)':38s} {'':>25s} {ctrl['training_mean']:7.2f}")
import re
print("\\nStarter controls (official starter code, Otsu estimator), held-out, 100 % coverage:")
for l in open(tabla):
    m = re.match(r"\\| starter: (\\w+) \\| ([\\d.]+) \\| ([\\d,]+) \\| ([\\d.,]+) \\|", l)
    if m: print(f"  {m[1]:22s} error {m[2]:>6s} pp   cost {m[3]:>11s}   coverage {m[4]}")
print("Regions within the 5 pp tolerance: cheap forest 3/12, expensive forest 3/12, unsupervised 5/12, training mean 0/12.")
""")
code("""
from IPython.display import Image, display
display(Image(filename=str(ROOT / "submission/fig1_error_cost_coverage.png")))
""")
md("""
*Figure 1.* A: held-out error against cost with the starter controls. B and C: internal tests; the grey band is random abstention (5-95 %). Panels B and C are discussed in section 6.
""")
md("""
## 4. What the measurement gets right and wrong
Predicted against true carbide fraction per region. The forest tracks the **training specimens more than the individual region**: within a held-out
specimen its predictions vary far less than the truth, and only 3 of 12 regions fall within the 5 pp tolerance. Per-image rank normalization
protects against brightness shifts but also flattens predictions; removing it made the error larger (14.0 to 19.1 pp, preregistered).
""")
code("""
print(f"{'region':30s} {'true %':>7s} {'pred %':>7s} {'error pp':>9s} {'risk':>6s}")
for r in low:
    print(f"{r['roi']:30s} {100 * r['verdad']:7.1f} {100 * r['fraction']:7.1f} {100 * (r['fraction'] - r['verdad']):+9.1f} {r['risk']:6.3f}")
print("within 5 pp:", sum(r["error_pp"] <= 5 for r in low), "of 12 | Pearson over regions:", round(float(np.corrcoef([r["verdad"] for r in low], [r["fraction"] for r in low])[0, 1]), 2))
display(Image(filename=str(ROOT / "submission/pred_vs_true.png")))
""")
md("""
## 5. Useful extra views and confident errors
For each region we compare the error with the cheap view and with the 25x more expensive one, and list the confident errors (large error with
a risk value no higher than the median).
""")
code("""
cheap = {r["roi"]: r for r in low}; dear = {r["roi"]: r for r in high}
delta = {k: dear[k]["error_pp"] - cheap[k]["error_pp"] for k in cheap}
print("expensive view helps by >1 pp:", sum(v < -1 for v in delta.values()), "| hurts by >1 pp:", sum(v > 1 for v in delta.values()), "| mean gain:", round(-np.mean(list(delta.values())), 2), "pp at ~25x the cost")
mejor, peor = min(delta, key=delta.get), max(delta, key=delta.get)
mediana = np.median([r["risk"] for r in low])
confiado = max((r for r in low if r["risk"] <= mediana), key=lambda r: r["error_pp"])
print(f"\\nHelpful extra view : {mejor}: {cheap[mejor]['error_pp']:.1f} -> {dear[mejor]['error_pp']:.1f} pp")
print(f"Harmful extra view : {peor}: {cheap[peor]['error_pp']:.1f} -> {dear[peor]['error_pp']:.1f} pp")
print(f"Confident error    : {confiado['roi']}: predicted {100 * confiado['fraction']:.1f} %, true {100 * confiado['verdad']:.1f} %, risk {confiado['risk']:.3f} (median {mediana:.3f})")
""")
md("""
## 6. Reliability and the accept / buy another view / abstain policy
We judged reliability signals on the **internal bench** (train on one specimen, test on the other two). The main tests were written down first, but not every signal was preregistered, and the forest ambiguity was also checked once, descriptively, on the saved
held-out rows. A signal counts only if it beats random abstention **within each specimen** (otherwise it merely recognizes which specimen is easy).
More than 45 signals were tried (forest ambiguity, view and model disagreement, perturbation stability, edges, shape, correlation length, histogram,
etch/dwell, out-of-distribution distance, calibration, two-tone separability and many more, by several AI assistants). **None was validated.**
""")
code("""
r = subprocess.run([sys.executable, "benchmark/diagnostic_decide.py"], capture_output=True, text=True, cwd=ROOT)
print(r.stdout[-1800:] or r.stderr[-1800:])
""")
md("""
**Figure 1** (section 3) shows the policy results: panel B is error against coverage and panel C the share of accepted answers still off by more than 5 pp.
Both stop signals stay inside the band of random abstention.
""")
code("""
base = cargar(SAVED / "figura/interno_base.csv")
mejores7 = sorted(r["error_pp"] for r in low)[:7]
print("Ceiling check (held-out, uses the answers): even keeping the 7 best of 12 regions,", sum(x > 5 for x in mejores7), "of 7 would still exceed 5 pp, because only 3 of 12 regions are within tolerance.")
""")
md("""
**Result.** The program implements the three decisions (`benchmark/candidates/claude_code_decide.py`: accept if the image separates into two grey tones,
otherwise request the expensive view, otherwise abstain), but the rule is **experimental and not validated**: 54 % coverage, accepted error 14.3 pp against
14.0 pp accepting everything and 13.8 pp deciding at random (p = 0.67). Our reported measurement therefore **accepts everything**; we publish the risk
value without claiming it is a calibrated confidence. Wrong stops among accepted answers are high (9 of 12 held-out answers exceed 5 pp).
""")
md("""
## 7. A pretrained alternative: MicroNet (preregistered, one configuration)
A frozen ResNet18 pretrained on MicroNet micrographs (NASA, MIT) replaced the 14 hand-made features (same forest, no per-image rank).
It **failed the adoption rule** (internal MAE 19.66 against 13.96). Two things changed at once (encoder and normalization), so this says nothing
general about transfer learning. Weights are not needed to read this notebook; see `benchmark/PROTOCOL-MICRONET.md` to reproduce.
""")
code("""
import json
mn = cargar(SAVED / "micronet_m1/filas.csv")
for nombre, rows in (("Hand-made features (B)", base), ("MicroNet features (M1)", mn)):
    e = por_especimen(rows); print(f"{nombre:26s} AsCast {e['AsCast']:6.2f} | Q980_0h {e['Q980_0h_WC']:6.2f} | Q980_9h {e['Q980_9h_AC']:6.2f} | mean {np.mean([r['error_pp'] for r in rows]):6.2f} pp, within 5 pp: {sum(r['error_pp'] <= 5 for r in rows)}/24")
display(Image(filename=str(SAVED / "micronet_m1/pred_vs_real.png")))
""")
md("""
## 8. Physical interpretation (exploratory)
The full dataset is the **same 12 fields imaged many times** (about 64 conditions each), so it supports comparing acquisition settings, not generalizing to
new material. With a simple dark-pixel threshold (not our forest) and the reference masks, we measured how well grey level separates carbide from matrix.
""")
code("""
import statistics as st
F = list(csv.DictReader(open(SAVED / "patrones/fisica.csv")))
print("Median error of counting dark pixels (pp), by detector:")
for d in ("BSE", "SE", "InLens"): print(f"  {d:7s}", round(st.median(abs(float(r['desfase'])) for r in F if r['detector'] == d), 1))
print("BSE by accelerating voltage (kV):")
for v in ("5", "10", "20"): print(f"  {v:>3s} kV", round(st.median(abs(float(r['desfase'])) for r in F if r['detector'] == 'BSE' and r['voltaje'] == v), 1))
display(Image(filename=str(SAVED / "patrones/resumen_patron.png")))
""")
md("""
BSE (atomic-number contrast) separates carbide from matrix far better than SE or InLens (topography). Within BSE, higher voltage helps in all three specimens and
four microscopes (same field, paired: 20 kV beats 5 kV in 88 % of 86 pairs; against 10 kV, 68 % of 92). **Our forest does not share that gain** (next cell). A plausible reading, not tested: at low voltage the signal
comes from the surface, where the etch relief dominates. Two distinct failure modes appear: black etch grooves around carbides (AsCast) and a rough dark matrix
(quenched specimens, where the carbide is the *smoother* phase). The challenge replay does not offer another voltage.
""")
code("""
R = list(csv.DictReader(open(SAVED / "robustez/filas.csv")))   # frozen method B on ALL BSE images of the held-out specimens (descriptive, same 12 fields)
print(f"Frozen forest (trained on 10 kV crops of two specimens) on {len(R)} BSE images of the third specimen:")
for v in ("5", "10", "20"):
    e = [float(r["error_pp"]) for r in R if r["voltage"] == v]
    print(f"  {v:>2s} kV: n={len(e):3d}  median error {np.median(e):5.1f} pp  mean {np.mean(e):5.1f}  within 5 pp {100 * np.mean(np.array(e) <= 5):3.0f} %")
for s in ("AsCast", "Q980_0h_WC", "Q980_9h_AC"):
    d = [100 * (float(r["pred"]) - float(r["truth"])) for r in R if r["specimen"] == s]
    print(f"  {s:11s} median signed error {np.median(d):+6.1f} pp")
print("predictions span", round(100 * min(float(r["pred"]) for r in R)), "-", round(100 * max(float(r["pred"]) for r in R)), "% | true fraction spans", round(100 * min(float(r["truth"]) for r in R)), "-", round(100 * max(float(r["truth"]) for r in R)), "%")
""")
md("""
Applied to every BSE condition, the forest keeps the same error whatever the voltage, because its error is mostly a **per-specimen bias**. This is a descriptive check on the same 12 fields, not independent evidence.
""")
md("""
## 9. Limitations and conclusions
- **n = 3 specimens, 12 fields.** The held-out result is not independent; all differences below a few pp are descriptive.
- The cheap-view forest beats the training-mean constant (11.82 vs 14.26 pp) but follows the training specimens more than the image, and only 3 of 12 regions are within 5 pp.
- The expensive view costs 25x for 0.69 pp, helping 6 regions and hurting the other 6.
- **We did not find a validated signal for when to stop.** More than 45 signals were tried and none was validated; those that looked good recognized the specimen, not the measurement, or failed on new images.
- Even perfect abstention would leave most accepted answers outside 5 pp, because the measurement itself is the bottleneck.
- Physical insight: with a simple threshold, detector and voltage explain much of the error; with our forest, the per-specimen bias dominates and voltage does not help.

**AI use.** Code and analysis were produced with AI assistants (Claude Code, Claude Fable; candidates and reviews from OpenAI, Xiaomi MiMo, DeepSeek, NVIDIA and ChatGPT models). **Team:** IEQ369, SaulCr0c0, ErikaCA99.
**Data:** HCCI SEM dataset, Bachmann, Stiefel, Mueller and Muecklich, Zenodo 10.5281/zenodo.21931379, CC BY 4.0; starter by DL4EM.
""")
for i, c in enumerate(celdas):
    c["id"] = f"c{i:02d}"
nb = {"cells": celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
salida = RAIZ / "archive" / "notebook_16dec" / "TrustSEM.ipynb"
salida.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("escrito", salida, len(celdas), "celdas")

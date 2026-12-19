"""Generate notebooks/notebook_defi118_complet.ipynb (the deliverable notebook).

The notebook runs the whole pipeline (locally or on Kaggle with a GPU), then reads the result
files and presents the answer first and the evidence after. Regenerate it after editing:

    python notebooks/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Can we trust the atoms? (challenge 1.18)

**Question.** Does image enhancement improve the *measurement* of atomic columns (detection and
position), and can we tell, image by image and column by column, when it fails?

**Approach in one line.** Same fixed detector before and after each enhancer; every error is
attributed to the detector, the noise or the enhancer; a calibrated probability that an image
meets F1 >= 0.8, a column-level probability and error bound, and a one-sided domain guard; all
choices frozen on development scenes before any evaluation image is opened.

*Runs end to end from an empty environment. On Kaggle, enable Internet and a GPU accelerator; on Colab, choose a GPU runtime.*"""),
    md("## 0. Setup"),
    code("""import os, sys, subprocess, pathlib

REPO_URL = "https://github.com/SAAR-Lab/mic-can-we-trust-atoms"
ON_KAGGLE = pathlib.Path("/kaggle/working").exists()
ON_COLAB = "google.colab" in sys.modules
ON_CLOUD = ON_KAGGLE or ON_COLAB
MAX_SCENES = None      # e.g. 3 for a quick smoke run; None = full challenge data
WORKERS = os.cpu_count()
RESUME = True          # Kaggle: resume from trust118_state.tar of an attached earlier run, if any
STATE = "trust118_state.tar"  # cache (detections, tables, models; no enhanced images) + results

if ON_CLOUD:
    WORK = pathlib.Path("/kaggle/working" if ON_KAGGLE else "/content") / "mic-can-we-trust-atoms"
    if not WORK.exists():
        url = REPO_URL
        try:  # private repository: add a Kaggle secret named GITHUB_TOKEN
            from kaggle_secrets import UserSecretsClient
            url = REPO_URL.replace("https://", f"https://{UserSecretsClient().get_secret('GITHUB_TOKEN')}@")
        except Exception:
            pass
        subprocess.run(["git", "clone", "--depth", "1", url, str(WORK)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(WORK / "starter[synthetic,wei]"),
                    "-e", str(WORK), "bm3d"], check=True)
else:
    WORK = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
os.chdir(WORK)
for p in (WORK / "src", WORK / "starter" / "src"):
    sys.path.insert(0, str(p))
os.environ["TRUST118_WORK"] = str(WORK)
if ON_CLOUD:  # bulky data and cache outside the working folder (saved output, size and file-count limits)
    os.environ["TRUST118_DATA"] = "/tmp/trust118/data"
    os.environ["TRUST118_CACHE"] = "/tmp/trust118/cache118"
if MAX_SCENES:
    os.environ["TRUST118_MAX_SCENES"] = str(MAX_SCENES)
if ON_KAGGLE and RESUME and not pathlib.Path("/tmp/trust118/cache118").exists():
    prev = sorted(pathlib.Path("/kaggle/input").glob(f"**/{STATE}"))
    if prev:  # add the earlier run as an input of this notebook to resume it
        print("resuming from", prev[0])
        subprocess.run(["tar", "-xf", str(prev[0]), "-C", "/"], check=True)
import torch
print("work dir:", WORK, "| GPU:", torch.cuda.is_available(), "| CPUs:", WORKERS)"""),
    md("""## 1. Run the pipeline

Stages, in protocol order: `prepare` (checksum-verified downloads), `reproduce` (starter numbers
first), `train` (networks on dev-train scenes only), `develop` (dev-calib only: tuning, main-track
choice, confidence models, **freeze**), `evaluate` (frozen, ladder evaluation scenes), `transfer`
(frozen, experimental then Wei), `report` (figures). Every stage resumes from the cache."""),
    code("""RUN_PIPELINE = True
if RUN_PIPELINE:
    args = [sys.executable, "-u", "-m", "trust118.run_all", "--stage", "all", "--workers", str(WORKERS)]
    if MAX_SCENES:
        args += ["--max-scenes", str(MAX_SCENES)]
    try:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              bufsize=1) as proc:
            for line in proc.stdout:  # stream the log into the notebook
                print(line, end="", flush=True)
    finally:
        if ON_KAGGLE:  # keep the state, even after a failure, so that a later run can resume
            members = [p for p in ("tmp/trust118/cache118", str((WORK / "results").relative_to("/")))
                       if pathlib.Path("/", p).exists()]
            subprocess.run(["tar", "-cf", f"/kaggle/working/{STATE}", "--exclude=*/enh", "-C", "/", *members])
            print("state saved:", round(pathlib.Path(f"/kaggle/working/{STATE}").stat().st_size / 1e9, 2), "GB")
    if proc.returncode:
        raise RuntimeError(f"pipeline failed with exit code {proc.returncode}")"""),
    code("""import json
import pandas as pd
from IPython.display import Image, Markdown, display
from trust118 import config, report
pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 4)
OUT = config.OUT
R = report.load(OUT)
FIG = OUT / "figures"
display(Markdown("## The answer first\\n\\n" + report.headline(R)))"""),
    md("""## 2. Data, splits and the freeze

* **Ladder** (Zenodo 10.5281/zenodo.10887716): 500 procedural scenes x 12 noise variants. The
  challenge's deterministic split gives development ("validation") and evaluation ("test") scenes.
  Development scenes are split again *by scene* into **dev-train** (network training) and
  **dev-calib** (detector tuning, main-track selection, every confidence model).
* **Experimental**: the ten annotated ParticleLocSeg images (the paper announces nine; the file has ten).
* **Wei** (doi:10.18126/E73H-3W6N): 94 raw experimental images after the importer's exclusions
  (0145-0154), resampled by label group.
* **External model, declared**: the published ParticleLocSeg localisation U-Net (CC BY 4.0).

The freeze record below is written at the end of development; every evaluation stage recomputes
its fingerprint and refuses to run if anything (thresholds, models, configuration) changed."""),
    code("""fr = R["freeze"]
print("frozen at", fr["frozen_at_utc"], "| fingerprint", fr["fingerprint"])
print("main track:", fr["choice"]["method"], "+", fr["choice"]["detector"],
      "| acceptance threshold:", fr["choice"]["acceptance_threshold"])
print("tuned thresholds:", json.dumps(fr["tuned"]))
pd.DataFrame(fr["choice"]["ranking"]).head(10)"""),
    md("""### Reproduction of the starter before any change
Our chain must give the starter's published numbers (raw / Gaussian, detector unchanged)."""),
    code("""pd.DataFrame({(s, m): v for s, d in R["reproduction"].items() for m, v in d.items()}).T"""),
    md("""## 3. Results at full coverage (synthetic evaluation scenes)

Every evaluation image is included, failures too. Intervals resample whole scenes."""),
    code("""full = R["ladder"]["full"]
full.sort_values(["detector", "f1"], ascending=[True, False])[
    ["method", "detector", "n_images", "f1", "f1_lo", "f1_hi", "precision", "recall", "missed", "extra",
     "mean_error_px", "failure_rate"]]"""),
    code("""display(Image(FIG / "fig1_enhancement.png"))
R["ladder"]["ap"].sort_values("ap", ascending=False)"""),
    md("""**Reading guide.** (a, b) F1 and matched error by noise level, same fixed detector. Matched
error must be read with recall: a method can lower it by missing the hard columns. (c) Precision-
recall of detector v2 swept over its threshold: a real gain keeps its curve above raw everywhere;
a mere change of operating point crosses it. (d) Column attribution at noise levels 6-11."""),
    md("## 4. Bias and spread by re-noising, and the information limit of the raw data"),
    code("""print("noise-model fidelity (real vs re-noised raw F1):")
display(R["ladder"]["bv_check"].groupby("level")[["f1_real", "f1_renoised"]].mean())"""),
    md("""## 5. Knowing when it fails: image confidence

`image_confidence` is the calibrated probability that the image meets the official criterion
(F1 >= 0.8). Scores below: AURC, E-AURC (excess over the oracle), AUGRC (mean risk of an
undetected failure, Traub et al. 2024) and failure-detection AUROC. They are shown for every
enhancer, because a score can only be judged where failures exist."""),
    code("""sel = R["ladder"]["selective"]
d = fr["choice"]["detector"]
sel[(sel.detector == d)].pivot_table(index="method", columns="signal", values=["augrc", "auroc"]).round(4)"""),
    code("""display(Image(FIG / "fig2_trust.png"))
print("official selective points, main track:")
display(pd.DataFrame(R["ladder"]["official"][f"{fr['choice']['method']}+{d}"]["selective"])[
    ["requested_coverage", "coverage", "accepted_failure_rate", "reliable_yield", "f1", "mean_error_px"]])
print("acceptance rule frozen on dev-calib, applied to evaluation scenes:")
R["ladder"]["acceptance"]"""),
    code("""print("calibration of P(F1 >= 0.8) on evaluation scenes:")
display(R["ladder"]["calibration"])
print("column confidence:")
R["ladder"]["columns"]"""),
    code("""print("image-model coefficients (standardised features; ablation by magnitude):")
pd.DataFrame({k: v["coef"] for k, v in R["dev"]["confidence"].items()})"""),
    md("""## 6. Where to trust: column reliability maps
Green: column with P(true) >= 0.5; red: doubtful column; orange: probable missed column (a lattice
site predicted by the neighbours and supported by the raw-data likelihood test)."""),
    code("""display(Image(FIG / "fig3_maps.png"))"""),
    md("## 7. Transfer: ten experimental images, then Wei (everything frozen)"),
    code("""E = R["experimental"]
display(E["full"].sort_values("f1", ascending=False)[["method", "detector", "f1", "f1_lo", "f1_hi", "precision",
                                                      "recall", "mean_error_px", "failure_rate"]].head(12))
print("annotation floor (median reference-to-fit distance, px):", round(E["floor"].median_ref_to_fit_px.median(), 3))
display(Image(FIG / "fig4_transfer.png"))"""),
    code("""W = R["wei"]
if W["full"] is not None:
    display(W["full"].sort_values("f1", ascending=False)[["method", "detector", "f1", "f1_lo", "f1_hi",
                                                          "mean_error_px", "failure_rate"]].head(12))
    pm = W["per_material"]
    display(pm[(pm.detector == d) & pm.method.isin([fr["choice"]["method"], "raw"])]
            .pivot_table(index="material", columns="method", values=["f1", "median_image_error_nm"]).round(3))
    display(W["half_angstrom"])
    pi = W["per_image"]
    print("images harder than development data (confidence capped):",
          int(pi.drop_duplicates("image_id").harder_than_dev.sum()), "of", pi.image_id.nunique())
    display(W["selective"][W["selective"].detector == d].pivot_table(index="method", columns="signal", values="auroc").round(3))"""),
    md("""## 8. Separate track: learned detectors, and "enhance for the eye, measure on raw"

The heatmap ensemble (trained on dev-train scenes) and the external ParticleLocSeg model are
reported separately from the fixed-detector comparison, as the protocol requires."""),
    code("""for name in ("ladder", "experimental", "wei"):
    t = R[name]["measure_on_raw"]
    if t is not None:
        print(name)
        display(t[["method", "detector", "track", "f1", "mean_error_px", "failure_rate"]].head(8))"""),
    md("## 9. Interpretation"),
    code("""display(Markdown(report.interpretation(R)))"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
path = Path(__file__).with_name("notebook_defi118_complet.ipynb")
nbf.write(nb, path)
print("written", path)

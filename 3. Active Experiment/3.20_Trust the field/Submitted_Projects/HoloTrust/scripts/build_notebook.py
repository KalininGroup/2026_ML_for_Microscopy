"""Rebuild the clean, editable starter notebook from small native cells."""

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
nb.cells = [
    md("""# Trust the field

When is an electron hologram good enough? This notebook runs a small CPU baseline, shows phase uncertainty and acquisition decisions, and optionally inspects real public vacuum holograms.

Open to participants at **every hackathon site**. The default demo is synthetic; no data download or GPU is required after setup.

**Colab:** choose **File → Save a copy in Drive**, then **Runtime → Run all**. Setup obtains the public starter code and preserves your checkout on reruns. Export results before disconnecting. Use **Runtime → Change runtime type → GPU** only if you need it; availability varies."""),
    code("""from pathlib import Path
import importlib.util
import os
import subprocess
import sys

REPO_NAME = "michack3-trustworthy-holography"
REPO_URL = "https://github.com/DL4EM/michack3-trustworthy-holography.git"
IN_COLAB = importlib.util.find_spec("google.colab") is not None if importlib.util.find_spec("google") else False

def is_repo(path):
    return (path / "pyproject.toml").is_file() and (path / "src/holo_challenge/core.py").is_file()

candidates = [Path.cwd(), *Path.cwd().parents]
if IN_COLAB:
    candidates.append(Path("/content") / REPO_NAME)
ROOT = next((path for path in candidates if is_repo(path)), None)
if ROOT is None and IN_COLAB:
    ROOT = Path("/content") / REPO_NAME
    if ROOT.exists():
        raise RuntimeError(f"{ROOT} exists but is not the starter repository. Your files were preserved; choose a fresh runtime after saving them.")
    completed = subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", "main", REPO_URL, str(ROOT)],
        capture_output=True, text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    if completed.returncode or not is_repo(ROOT):
        raise RuntimeError("Could not download the public starter. Check the runtime's internet connection and retry setup. See docs/colab.md for local installation instructions.")
if ROOT is None:
    raise RuntimeError("Run this notebook from the repository root or notebooks/ directory. Follow the README's local installation commands first.")
ROOT = ROOT.resolve()
for name, module in list(sys.modules.items()):
    if name == "holo_challenge" or name.startswith("holo_challenge."):
        location = getattr(module, "__file__", None)
        if location and not Path(location).resolve().is_relative_to(ROOT / "src/holo_challenge"):
            raise RuntimeError("A different holography checkout is already imported. Restart the runtime/kernel before switching checkouts; existing files are preserved.")
os.chdir(ROOT)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)])
# Editable imports work immediately in this already-running kernel.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
print("Repository:", ROOT)
print("Default computation: CPU. No GPU is required.")"""),
    md("""## Run the offline baseline

Six procedural scenes use independent object/reference observations. At 4, 8 and 16 frame pairs the policy accepts, requests more, or rejects the measurement. It does not see synthetic truth; the evaluator uses truth after decisions are made. Frame cost includes reference acquisition.

Use these small, smooth-phase scenes to check your implementation. Keep test scenes untouched while developing; use experimental data to assess microscope performance."""),
    code("""from holo_challenge.demo import run
from IPython.display import Image, display
import json

summary = run(ROOT / "results/demo", split="validation")
print(json.dumps(summary, indent=2))
display(Image(filename=str(ROOT / "results/demo/baseline.png")))"""),
    md("""## Inspect decisions and uncertainty

Intervals use independent frame-pair measurements and a correction for the three scheduled looks. They are model-based and do not remove reconstruction bias or correlated experimental drift. Low accepted-case error must be read alongside accepted coverage, interval width and cost. The heatmap is a repeat standard error, not a simultaneous spatial confidence band."""),
    code("""import csv
with (ROOT / "results/demo/measurements.csv").open() as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    if row["policy"] == "quality_gate":
        print("scene", row["scene"], "decision", row["decision"],
              "total frames", row["total_frames"], "half-width/rad", row["half_width_rad"],
              "error/rad", row["measurement_error_rad"])
# Design your own truth-free decision rule in src/holo_challenge/core.py.
# Freeze changes before running split="test" and report every evaluation case."""),
    md("""## Optional public vacuum holograms

Set `RUN_PUBLIC = True` to retrieve the **82 MB** CC BY 4.0 HoloDenoiser archive. Preparation checks size/MD5, ZIP safety/CRC, all 78 TIFF decodes and filename pairing (38 complete pairs and two unpaired references). A browser-downloaded local `Extracted.zip` can be supplied with `LOCAL_ARCHIVE` if Zenodo is unavailable.

This exercise selects the Counting-dose10 exposure-1.0 object/reference pair. Inspect the marked FFT sideband. Use this exposure series for reconstruction diagnostics; sequential scoring requires independent repeated acquisitions."""),
    code("""RUN_PUBLIC = False
LOCAL_ARCHIVE = None  # Optional path to an already downloaded, verified source archive

if RUN_PUBLIC:
    from holo_challenge.download import download, prepare
    from holo_challenge.public import inspect_pair
    archive = Path(LOCAL_ARCHIVE) if LOCAL_ARCHIVE else download(ROOT / "data/raw/Extracted.zip")
    manifest = prepare(archive, ROOT / "data/public")
    print(len(manifest["files"]), "TIFFs;", len(manifest["pairs"]), "complete pairs")
    print("Unpaired references:", manifest["unpaired"])
    report = inspect_pair(ROOT / "data/public", ROOT / "results/public")
    print(json.dumps(report, indent=2))
    display(Image(filename=str(ROOT / "results/public/vacuum_pair.png")))
else:
    print("Public download skipped. Enable RUN_PUBLIC when ready.")"""),
    md("""## Optional GPU Fourier example

GPU availability is not guaranteed in Colab. NumPy/SciPy continue to run on the CPU even when a GPU runtime is selected. The following optional cell performs the same sideband operation with **PyTorch** on CUDA when available (CPU otherwise), then checks agreement with the baseline. This is a starting point for larger batches or neural extensions, not evidence that tiny examples need a GPU.

Colab normally includes PyTorch. If it is missing locally, skip this optional cell or install the appropriate PyTorch package for your platform; do not replace Colab's CUDA stack."""),
    code("""RUN_GPU_EXAMPLE = False
if RUN_GPU_EXAMPLE:
    import numpy as np
    import torch
    from holo_challenge.synthetic import simulate
    from holo_challenge.core import sideband_wave
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    objects, references, truth = simulate(100, pairs=4)
    tensor = torch.as_tensor(objects, device=device, dtype=torch.float64)
    h, w = tensor.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    demodulated = tensor * torch.exp(-2j * torch.pi * (28*x.to(torch.float64)/w))
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float64) * h
    fx = torch.fft.fftfreq(w, device=device, dtype=torch.float64) * w
    distance = torch.sqrt(fy[:,None]**2 + fx[None,:]**2)
    aperture = torch.where(distance <= 4, 1., torch.where(distance < 8, .5*(1+torch.cos(torch.pi*(distance-4)/4)), 0.))
    waves = torch.fft.ifft2(torch.fft.fft2(demodulated) * aperture)
    cpu_wave, _ = sideband_wave(objects[0])
    np.testing.assert_allclose(waves[0].cpu().numpy(), cpu_wave, rtol=1e-5, atol=1e-5)
    print("Device:", device, "— batch Fourier result agrees with CPU baseline.")
else:
    print("GPU extension skipped; CPU baseline is complete.")"""),
    md("""## Save your results

This ZIP contains generated results, not raw microscopy data. Download it before your Colab runtime ends. Save a notebook copy with your changes and record code/data versions for reproducibility. Consult `docs/evaluation.md` before interpreting or comparing scores."""),
    code("""import shutil
archive_path = shutil.make_archive(str(ROOT / "results-export"), "zip", root_dir=ROOT / "results")
print("Results archive:", archive_path)
if IN_COLAB:
    from google.colab import files
    files.download(archive_path)
else:
    from IPython.display import FileLink
    display(FileLink(archive_path))"""),
]
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "colab": {"name": "01_getting_started.ipynb", "provenance": []},
}
path = Path(__file__).resolve().parents[1] / "notebooks/01_getting_started.ipynb"
nbf.write(nb, path)
print(path)

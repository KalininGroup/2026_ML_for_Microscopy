# Physics-informed inverse electron-beam lithography

**Leopoldo Molina-Luna and Daniel Vásquez** · AEM, TU Darmstadt  
Microscopy Hackathon 3 · TwinLitho · Challenge 3.21

[Scientific report](Report.pdf) · [Benchmark predictions](benchmark.csv) · [All metrics](summary.csv) · [Complete reproducible archive](TwinLitho_AEM_TU_Darmstadt.zip)

Given a target mask, a compact U-Net predicts an electron dose map. A differentiable simulator models scattering, drift and development during training. The same nominal plan is tested under shifted conditions.

## Submitted benchmark

Each cell gives mean IoU / mean normalized dose from [summary.csv](summary.csv). The shift reuses the held-out plans.

| Method | Held-out layouts | Unseen bowties | Process shift |
|---|---:|---:|---:|
| Physics, 35 steps | 0.320 / 0.331 | 0.795 / 0.239 | 0.082 / 0.331 |
| Supplied ML | 0.207 / 0.311 | 0.794 / 0.296 | 0.097 / 0.311 |
| **Selected U-Net** | **0.850 / 0.606** | **0.945 / 0.548** | **0.261 / 0.606** |

The Selected U-Net used 83% more mean dose than Physics 35 on held-out layouts and 2.29× its dose on bowties. The public shift (core 1.35 nm, gain 0.87, drift +4 and 0 pixels) lies inside the training ranges. All results are synthetic. Virtual recipes are for simulation only.

## Post-submission analysis, unpublished

[Equal-dose controls and out-of-range process shifts](followup/FOLLOWUP.md) documents the follow-up experiments separately from the submitted scores.

## Interactive lab
[Open the live simulator](https://aem2026-molina-luna.github.io/TwinLitho-AEM/) · [Open the research notebook](TwinLitho_AEM.ipynb)

**Offline** — Download the repository with Code → Download ZIP and extract it. Open index.html or double-click Launch.bat on Windows. The interactive comparison runs locally without Python. Select any of 20 benchmark layouts, change exposure gain, core width or drift and export both sets of maps as JSON. The page uses fixed plans and computes development live. JSON exports use the TwinLitho-AEM.simulated-maps schema, version 1. Reshape each flattened map in row-major order using shape. The pitch_nm and units fields specify the physical scale and errorKey decodes the error map.

**New layouts** — Install the dependencies below, then install JupyterLab with python -m pip install jupyterlab in the same environment. Run python -m jupyterlab TwinLitho_AEM.ipynb and edit the family and seed. The notebook runs the actual CPU checkpoint.

**Verification** — Run verify.py directly in the repository after installing dependencies. Keep the submission ZIP in place. The script restores the four required virtual inputs if absent. To regenerate index.html from the plans run python build_site.py and then node test.cjs with Node 24 to compare all 64 plan and condition combinations against the benchmark.

For a complete local copy of the original submission, extract the linked submission archive into a new directory. It includes the supporting experiment folders, virtual recipes and documentation.

## Results and files

Start with Report.pdf. The submitted method is Selected U-Net. benchmark.csv has one row per evaluation case in the reference schema. plans.npz contains the 20 predicted maps keyed by family_seed. The 12 nominal plans are reused under process shift. all_scores.csv adds the four organizer methods from baseline.csv (original notebook run on this machine). summary.csv contains the 15 split and method averages.

## Reproduce from the checkpoint
Extract the archive into a writable directory. Run from that directory with 64-bit Python 3.11. The tested host was Windows on Snapdragon X1E80100 with x86-64 Python 3.11.18, PyTorch CPU using 4 threads and OpenBLAS limited to 1 thread. On Windows PowerShell use these commands.

~~~powershell
py -3.11 -m venv .venv
$env:OPENBLAS_NUM_THREADS="1"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe score.py
.\.venv\Scripts\python.exe verify.py
~~~

**Linux and macOS.** The exact torch==2.15.0+cpu wheel uses the PyTorch CPU index in requirements.txt. Keep that index on Linux to avoid downloading large CUDA dependencies. macOS may lack a compatible +cpu wheel. Use a supported Linux environment to reproduce the pinned build if the wheel is unavailable. The browser demo runs without PyTorch.

On Linux use python3.11 -m venv .venv, export OPENBLAS_NUM_THREADS=1 and substitute .venv/bin/python for the Windows executable. Installation requires network access. Evaluation uses only local files. Run in a copy to preserve submitted outputs. score.py replaces the benchmark, summary, all_scores and plans files. Timing varies. verify.py recomputes scores and writes trade/SEM_forward.json and trade/STEM_forward.json after importing the corresponding bowtie JSON exports. It checks simulated delivery and recipe lengths. No microscope is connected.

## Retraining and experiments
Use the environment above and run scripts from the root with its Python executable.

1. Optional generate.py rebuilds train.npz and validation.npz using seed 427. Lines, dots and rings use seeds 0–63 for training and 500–511 for validation. Each target has nominal parameters and four independent draws of core width (0.85–1.45 nm), gain (0.82–1.18), integer dx (0–4) and dy (−3 to 1). The included nominal dose labels are unused by training. check.py checks the differentiable simulator.
2. train.py trains for 30 epochs with seed 42, AdamW, batch size 16 and cosine learning rate 0.004 to 0.0004. It replaces best.pt and history.csv. The reported model uses epoch 25 and scale 1.0. Floating-point differences may alter model selection. In this checkout, score.py and plot.py select the minimum-dose setting retaining at least 98% of both validation scores. They read trade/validation_curve.csv or its archived copy and verify the submitted gain and cutoff. For exact predictions use the packaged checkpoint.
3. sweep.py reproduces the validation grid and fresh tests, writing trade/ and the virtual examples. It selects by validation alone. dots.py then dot_check.py run the separate virtual correction study. plot.py regenerates the supporting plots. verify.py replays exported plans. See [the sweep guide](evidence/GUIDE.md) for the sweep protocol. The shared process draws use seed 8741.
4. robustness.py and second.py reproduce the earlier, unfiltered U-Net dose controls in robust/ and second/. See [the dose-control methods](evidence/METHODS.md). maps.py makes the earlier failure panel. These are supporting experiments, separate from the final score table. The report shows the submitted model's failure cases.
5. The benchmark splits use lines/dots/rings 100–103, bowtie 200–207 and the original 12 masks under shifted conditions. The reference baseline run uses the organizer notebook with seed 2026. Its repository, license and submission instructions are linked below. To regenerate baseline.csv use the original notebook's results/benchmark.csv before running score.py.

## Sources
TwinLitho by Kenan Elibol, revision 4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f. LICENSE is the upstream MIT license. The supplied simulator modules are retained for reproducibility.
https://github.com/KenanElibol/TwinLitho/tree/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f
https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/SUBMISSION.md

The study uses synthetic data only. AI assistance was used for development, analysis and preparation of the report.



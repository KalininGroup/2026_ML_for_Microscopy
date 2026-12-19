# Reproducibility guide

## Environment

Python 3.11. Install the public dependencies separately. Do not bundle proprietary Digital Twin or AutoScript wheels. The three numerical library versions below are the recorded frozen requirements; other requirements are not a complete environment lock.

Windows PowerShell example (start in this release checkout):

```powershell
$release = (Get-Location).Path
$deps = Join-Path $HOME "REVEAL-EM-public-dependencies"
New-Item -ItemType Directory -Force $deps | Out-Null
Set-Location $deps
git clone https://github.com/ben-mengz/EDMORE.git
git -C EDMORE checkout --detach 82263a15a1d7be477c970e7fa24680b154ec2aea
git clone https://github.com/christophys/MLM3_Challenges.git
git -C MLM3_Challenges checkout --detach 7043f1dde98d5efa0c4d75bc4a541c51acc56750
$env:EDMORE = Join-Path $deps "EDMORE"
$wrapper = Join-Path $deps "MLM3_Challenges"
# Set PYTHONPATH to the directory actually containing the mlm3 package.
if (!(Test-Path "$wrapper/mlm3")) { throw "Locate the mlm3 package in the pinned checkout and set wrapper accordingly." }
$env:PYTHONPATH = $wrapper
Set-Location $release
py -3.11 -m venv .venv
$py = Join-Path $release ".venv/Scripts/python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py verify_release.py
& $py run_reveal_l1.py --help
```

Consult the pinned upstream setup instructions for additional platform dependencies. Exact installation on a new machine must still be tested. Do not use Python optimized mode (`-O`): the frozen launcher uses assertions for some checks.

## Authorized practice server and inference

The public challenge documents a standalone `mlm3.column_oracle.server` on port 8790. Use its `--help` and official instructions to start a NEW, isolated, authorized L1 practice server for the chosen seed, with budget 3000 and no truth-access flag. Never restart an ongoing instrument session or discard a counter just to test this package. On a separate terminal with the same environment, run:

```powershell
& $py run_reveal_l1.py
# Explicit acquisition permission; requires fresh L1 server, count 0, budget 3000.
& $py run_reveal_l1.py --execute
```

Output is written below `~/REVEAL-EM-results/L1_integrated_*`: manifest, stage logs, and final submission JSON. Stage-specific folders retain observations. The solver does not score the candidate. For authorized public practice only, the official evaluator can be invoked separately on the frozen output (`python -m mlm3.column_oracle.score PATH_TO_SUBMISSION_JSON`). Never invoke it as part of inference or on a secret evaluation environment.

The published ledger preserves recorded five-seed results. Re-running the full benchmark requires the pinned simulator, five independent authorized fresh practice sessions, and computational resources. No execution or new acquisition is performed by the offline release verifier.

## Provenance

All Python source paths are relative to the original frozen `release/` directory. `SOURCE_MANIFEST.json` records the original Git blob SHA-1 and file SHA-256. `HELDOUT_RESULTS.json` is the unchanged verified benchmark ledger. Documentation and the release verifier are new publication-layer files; they are not part of the measured solver. The standalone baseline is retained because it is invoked by the frozen integrated launcher. The manifest records the original evidence commit reference, the expected benchmark Git blob and the local retrieval method; a matching local copy is permitted only if its exact Git blob is verified.

# ChromaGuard — Qatar AISCIA Camera Filter Challenge

Prototype v0.1. Not yet validated on the official photographs. No leaderboard result claimed.

## Method
The filter estimates illumination from inter-well plastic patches. It fits a robust, regularized spatial log-RGB plane, applies channel-wise gain correction to the whole frame, and uses within-well Lab heterogeneity, asymmetry and edge features to flag suspicious wells. It never uses recipe labels, capture identities, hashes or stored target well colours. All thresholds are preliminary engineering choices, not fitted on the official dataset.

## Windows PowerShell quick start
Extract this ZIP into a new folder, separate from REVEAL-EM. In PowerShell, enter that folder:

```powershell
git clone https://github.com/souhilsid/SDL-Filter-Challenge.git upstream
python -m pip install -r .\upstream\requirements.txt
python -m pip install opencv-python-headless
python .\smoke_test.py
python .\benchmark.py --upstream .\upstream --quick --seeds 17 --out quick_results.json
```

If the official data use Git LFS and files are pointers, install Git LFS then run `git -C upstream lfs pull`. Do not modify the official evaluator.

## Candidate comparison (optional, potentially lengthy)
```powershell
python .\benchmark.py --upstream .\upstream --seeds 17 42 --out tuning_results.json
```
Inspect plain and hard results: lower score is better; monitor Match, Stable, Kept (at least 0.85), Flags F1, and runtime. The script creates variant .py files in variants/. It writes the JSON after each completed evaluation. Select on the tuning results, then validate that candidate against the starter on separate augmentation seeds, e.g.:
```powershell
python .\benchmark.py --upstream .\upstream --validate --candidate .\variants\default.py --seeds 101 202 --out validation_results.json
```
Replace default.py by the candidate selected on tuning results. The seeds vary artificial corruption, not the underlying public photographs; this is not independent held-out image validation. Real hidden-data and live-test performance remain unknown. Do not repeatedly tune on the reserved seeds.

## Submission
Upload the verified winning .py file to the official challenge portal. If a candidate does not beat the starter reliably, do not claim improvement. Keep a separate GitHub repository containing the selected filter and README; the portal asks for that link. No automatic upload is performed here.

## Evidence and limits
`smoke_results.json` records a deterministic synthetic scene test executed in the authoring environment. It is not the official CIEDE2000 score. No real data were accessible in that environment. Synthetic glare/occlusion success does not establish real anomaly accuracy. Defaults, spatial model, and feature thresholds need official evaluation. The filter is stateless and uses NumPy/OpenCV only.

Official sources:
- https://github.com/souhilsid/SDL-Filter-Challenge
- https://github.com/souhilsid/SDL-Filter-Challenge/blob/main/scoring.py
- https://challenge.aiscia.com/microscopy-hackathon-1

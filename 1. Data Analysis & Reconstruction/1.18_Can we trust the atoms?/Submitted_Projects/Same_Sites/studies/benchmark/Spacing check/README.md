# A spacing can disappear even when global scores agree

Open [the explanation and mathematical proof](Assignment-audit/README.md) or [the five reusable research prompts](Assignment-audit/Prompts.md). See [audit.json](Assignment-audit/audit.json) and [crosscheck.json](Assignment-audit/crosscheck.json) for results.

## Run locally

Extract the entire ZIP. In this directory with Python 3.12, NumPy 2.2.6 and SciPy 1.18.1, run the two commands in order. Each script rewrites only its own audit tables and summaries. No network, model weights, microscope, GPU or new test set is required.

```powershell
python -I -B .\Assignment-audit\audit.py
python -I -B .\Assignment-audit\independent.py
```

This supplement contains the saved predictions, assignments, field statistics and coordinate arrays for the 94 Wei fields. The original study index, lock and verification receipts identify inputs by hash. They also list files from the wider experiment that are outside this compact replay. Full inference is a separate study. Previous results on these fields were already known before this exploratory check. No validation criteria have changed.

## Credit and scope

Coordinate data adapted from Jingrui Wei, Ben Blaiszik, Dane Morgan and Paul Voyles, [Benchmark Dataset for Locating Atoms in STEM images](https://doi.org/10.18126/E73H-3W6N), Materials Data Facility, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selection and conversion to NumPy coordinate arrays only. The audited copy differs from the catalogue. It has SHA-256 1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f. We kept 0144, omitted 0145 through 0154 and excluded disputed 0131 through 0140. Some fields share labels.

Predictions came from the [challenge starter](https://github.com/DL4EM/michack3-trustworthy-atoms/tree/cd3a2869c19a840492ccdd50ed6e9e414465baf3) and [ParticleLocSeg](https://doi.org/10.1038/s41524-024-01360-0) with [the published localization weights](https://zenodo.org/records/10887716), on the original input and a Gaussian-filtered copy with a one-pixel standard deviation. The supplemental methods use previously scored points only. Codex wrote the checks and documentation.

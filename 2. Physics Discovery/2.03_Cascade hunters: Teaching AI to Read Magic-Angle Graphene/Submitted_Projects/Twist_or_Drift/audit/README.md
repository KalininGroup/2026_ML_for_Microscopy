# Independent instrument audit

Use the main project's installation, set `CASCADE_HUNTERS_DATA` as instructed there, then run this from the repository root with a fresh output directory.

```bash
python audit/reproduce.py --out work/audit-new --workers 4
```

This takes a few hundred MB on disk and several minutes on a desktop CPU. It runs offline with the specified dataset. It creates a separate directory with a copy of the IPT library, new simulated examples and separate evaluation labels. Its internal split alias `test` refers only to these 1,032 newly generated items. No competition test IDs, labels or predictions are used in this audit.

The main CLI runs unchanged after its source hashes have been checked. The comparison rejects missing, malformed, non-finite or duplicate predictions. The weighted score comes from the official challenge package. Each template contributes its four instrument families at each of the three difficulty levels. The interval quantifies variation under paired resampling of entire templates with replacement. This conditional simulation audit cannot establish performance on novel materials, a new forward model or real measurements.

The operator specified this protocol separately from the Claude Code model selection workflow, before opening the audit scores. Both sides use the same generator and library. This is an internal held-out audit. The procedure does not provide external validation by an independent team. The project includes the protocol and reference metrics. The large arrays are reproducible locally and excluded from the repository.

The second experiment uses a separate seed fixed after the first audit. Keep the two draws in different output directories.

```bash
python audit/reproduce.py --confirm --out work/audit-confirmation --workers 4
```

The two reference files are `audit.json` and `confirm.json`. Both proposals identify 1,032 of 1,032 simulated triples exactly. The weighted near-hit rates for the supplied correlation baseline are 0.8304 and 0.8503. The second sample shares the material library and forward operator with the first.

`agreement.json` reports a separate post-lock comparison of predictions on the organizer’s unlabeled test. Pairwise agreement does not measure accuracy. `latest_test.json` records object verification at the pinned revision. The standard reproduction command checks the input files against `DATA.sha256`. No test answers are present.

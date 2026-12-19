# Reproducibility guide: Phase 3B and final submission

All commands run from the repository root. Paths use `/` (Linux/macOS). On Windows PowerShell, replace
`.venv/bin/python` with `.\.venv\Scripts\python.exe`.

## 1. Environment

The analyses ran with Python 3.13.3 and the pinned stack in `requirements-phase3b.txt` (identical scientific pins
to Phase 1/2, plus `PyYAML` and `pytest`). No GPU or deep-learning framework is required.

```bash
# Option A: Conda (any OS), created inside the repository and git-ignored
conda create -y -p ./.venv python=3.13.3
./.venv/bin/python -m pip install -r requirements-phase3b.txt

# Option B: venv
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-phase3b.txt
```

Set `OMP_NUM_THREADS=1` for every command below. The pipelines parallelise over processes, and nested BLAS
threads oversubscribe the CPU.

```bash
export OMP_NUM_THREADS=1
```

## 2. Repository and dataset

```bash
git clone --recurse-submodules https://github.com/Nuga-D/TEM-Hackathon-2026.git
cd TEM-Hackathon-2026
git submodule update --init --recursive        # if cloned without submodules
git -C official rev-parse HEAD                  # must print 8cc3755640e0c2b881a4c56113390a2a989ed2cc
```

The only dataset used is the pinned official one: `official/challenges/05-sample-instrument-beam/data/`
(`cases.csv`, `dev_labels.csv`, `series/case-000.npz` … `case-089.npz`). Verify it, and every other
integrity, schema and leakage check, with:

```bash
.venv/bin/python -m pytest tests -q
```

## 3. Reproduce earlier phases (optional; outputs are committed)

```bash
# Phase 1: unchanged official baseline
.venv/bin/python official/challenges/05-sample-instrument-beam/baseline.py \
    official/challenges/05-sample-instrument-beam/data /tmp/official_baseline_predictions.csv

# Phase 2 (overwrites results/phase2/*; run in a scratch worktree to compare against committed tables)
git worktree add --detach /tmp/tem_repro HEAD
rmdir /tmp/tem_repro/official && ln -s "$PWD/official" /tmp/tem_repro/official
(cd /tmp/tem_repro && "$OLDPWD/.venv/bin/python" -m src.phase2.features)   # ~35 min serial
(cd /tmp/tem_repro && "$OLDPWD/.venv/bin/python" -m src.phase2.modeling)
```

Expected: Phase 2 metrics reproduce exactly. Phase 2 features reproduce to < 1e-4 relative for 88/90 cases
(test cases 068 and 007 differ by 2.9 % / 0.06 % because of platform floating point in a sub-pixel optimiser).

## 4. Feature extraction (Phase 3B)

```bash
# Frozen 26-feature schema: Phase 2 columns from the committed table + unchanged Phase 3A extractor
.venv/bin/python -m src.phase3b.extract_frozen_features --split dev   # reproducibility check (~7 min, 4 workers)
.venv/bin/python -m src.phase3b.extract_frozen_features --split test  # ~20 min, 4 workers

# Phase 3B supplementary diagnostics v1.0 (label-free), ~1 min per split
.venv/bin/python -m src.phase3b.supplementary --split dev
.venv/bin/python -m src.phase3b.supplementary --split test
sha256sum -c results/phase3b/features/supplementary_v1_freeze.sha256
```

Outputs: `results/phase3b/features/{dev,test}_features_frozen26.csv` (+ `.manifest.json`) and
`results/phase3b/features/{dev,test}_features_supplementary.csv`. The development model input for the frozen
schema remains the committed `results/phase3a2/development_features_phase3a2.csv`. Its re-extraction agrees to
max |Δ| = 9e-10.

## 5. B1: reproduction and error audit

```bash
.venv/bin/python -m src.phase3b.b1_audit --phase2-repro-dir /tmp/tem_repro   # omit the flag if Phase 2 was not re-run
```

Outputs: `results/phase3b/b1/`.

## 6. B2/B3: model comparison and validation

Configuration: `configs/phase3b.yaml`. Every evaluation is cached in `results/phase3b/experiments/cache/` (keyed
by configuration name). Delete the cache to force a full recomputation.

The cache (~16 MB of per-configuration JSON) is **not committed** (`.gitignore`). The committed summaries
(`sweep_summary.csv`, `selection_summary.csv`), uncertainty tables and figures are its outputs. In a fresh clone,
re-run the sweep and selection stages before `uncertainty` or `report_figures`. Neither the test suite nor
`predict` needs the cache.

```bash
.venv/bin/python -m src.phase3b.experiments --stage sweep       # 216 configs x 3 protocols (~1-2 h on 8 cores)
.venv/bin/python -m src.phase3b.experiments --stage selection   # nested selection-procedure estimates (~35 min)
.venv/bin/python -m src.phase3b.uncertainty --permutations 30   # bootstrap / Wilson intervals, permutation test
# Optional, NOT run for the submission (stopped for time):
# .venv/bin/python -m src.phase3b.experiments --stage refine    # scaling / hierarchy / in-fold offsets / ensembles
```

Outputs: `results/phase3b/experiments/{sweep,selection}_summary.csv`, `results/phase3b/uncertainty/`.

## 7. Final model and test predictions

The final configuration is pre-declared in `configs/final_model.yaml`.

```bash
.venv/bin/python -m src.phase3b.predict                     # fit on 30 dev cases, predict 60 test cases
.venv/bin/python -m src.phase3b.predict --validate-only     # structural validation of the submission
```

Outputs:

- `submission/predictions.csv` (`case,origin`, 60 rows)
- `results/phase3b/final/test_predictions_detailed.csv` (class scores, margin, low-confidence flag, onset diagnostics)
- `results/phase3b/final/final_model_manifest.json` (configuration, selected candidate, input checksums)
- `results/phase3b/final/predictions_frozen_only.csv` (alternative using only the frozen 26-feature schema;
  `python -m src.phase3b.predict --alternative frozen_only`). This file is not submitted and is git-ignored.

### Provenance of `submission/predictions.csv` (the final, submitted output)

| Item | Value |
|---|---|
| Generating command | `OMP_NUM_THREADS=1 .venv/bin/python -m src.phase3b.predict` |
| Configuration | `configs/final_model.yaml` (`type: selection`, shortlist `with_supplementary`) |
| Training data | 30 development cases (`dev_labels.csv`) only |
| Selected candidate | `lda\|S`: shrinkage LDA on the S v1.0 diagnostics, README prior |
| Inputs (SHA-256 in `results/phase3b/final/final_model_manifest.json`) | `test_features_frozen26.csv`, `{dev,test}_features_supplementary.csv`, `results/phase3a2/development_features_phase3a2.csv` |
| Output SHA-256 | `6160ff6239e4476419e7441db2d65fc4cd2b8b899b7cbcf01df42a367a4dcc9f` |
| Content | header `case,origin`; 60 rows; 60 unique IDs = official test split; 25 sample / 12 instrument / 23 beam |
| Regeneration check | Re-running the command on 18 Dec 2026 reproduced the file byte-for-byte (`cmp` identical, same SHA-256) |
| Test labels | Not available and never accessed or inferred (`test_labels_accessed: false` in the manifest) |

Verify a checkout:

```bash
sha256sum submission/predictions.csv                     # 6160ff62...4dcc9f
.venv/bin/python -m src.phase3b.predict --validate-only  # structure, IDs, labels
.venv/bin/python -m src.phase3b.scorer_acceptance        # official scorer accepts the file (format check)
```

**Publication of the predictions.** The official challenge licence (`official/LICENSE.md` §1) allows participants
to publish their own code, results, figures and papers produced with the kit, with attribution. The challenge
README asks that submissions be open source. Committing the prediction file is therefore within the rules.

## 8. Official scoring

Organisers hold `TRUTH.csv`. The submission is scored with the unmodified official scorer:

```bash
.venv/bin/python official/challenges/05-sample-instrument-beam/score_origin.py submission/predictions.csv TRUTH.csv
```

The same scorer is applied to development out-of-fold predictions by `src.phase3b.uncertainty`, which writes a
temporary truth file containing only the public development labels.

`python -m src.phase3b.scorer_acceptance` runs the unmodified official scorer on `submission/predictions.csv`. It
uses a **placeholder** truth file: official test IDs and specimens with a constant dummy origin. This only proves
that the scorer parses the file and finds a valid prediction for all 60 test cases. The resulting number is
meaningless and is not a performance estimate. Output: `results/phase3b/final/official_scorer_acceptance.json`.

## 9. Figures and tables

```bash
.venv/bin/python -m src.phase3b.report_figures
```

Outputs: `results/phase3b/figures/*.{png,svg,pdf}`.

```bash
.venv/bin/python -m src.phase3b.methodology_diagram   # methodology_diagram.{svg,pdf,png} (vector + 600 dpi)
.venv/bin/python -m src.phase3b.physics_figure        # pair_matrix_physics.{png,svg,pdf}
```

The diagram checks the stated final model against the manifest and the coefficient table. The physics figure reads the
stored pair-residual matrices and diagnostics from `dev_features_supplementary.csv`. Nothing is refitted.

## 11. Literature verification and research documents

```bash
.venv/bin/python -m pip install -r requirements-docs.txt   # pypandoc_binary (pandoc 3.6.1), pypdf, python-docx
.venv/bin/python -m src.phase3b.verify_references          # Crossref + DOI check, 2022-01-01..2026-12-18 window
.venv/bin/python -m src.phase3b.build_documents            # full paper (PDF + DOCX) and the two-page paper, with checks
.venv/bin/python -m src.phase3b.build_two_page_paper       # two-page paper only: DOCX source -> LibreOffice PDF
```

`verify_references` needs network access. It sends only DOIs and a generic User-Agent. It writes
`docs/references/verified_references.json` (22/22 verified, all within the window).

`build_documents` needs Chromium (HTML → PDF) and LibreOffice (independent DOCX page count). It fails unless:
- the two-page paper is exactly 2 pages. Its editable source is the two-column Word document
  `docs/TWO_PAGE_RESEARCH_SUMMARY.docx`, built with python-docx by `build_two_page_paper.py`, which reads every
  number from the result CSVs and asserts the headline values. The PDF is the LibreOffice export of that DOCX, so
  the page count of the PDF is the page count of the DOCX;
- every numbered citation resolves;
- no reference list contains a pre-2022 year or a DOI outside the verified bibliography.

Build intermediates go to `docs/build/` (git-ignored). The search log and the reference-to-claim map are in
`docs/VALENCY_LITERATURE_REVIEW.md`. The Valency MCP tool was not available in this session; general web search
plus Crossref verification was used, as disclosed there.

## 10. Determinism

- Outer splits: `RepeatedStratifiedKFold(5, 10, random_state=20261218)`, `LeaveOneGroupOut` by specimen, and all
  15 leave-two-specimens-out pairs. All are identical for every configuration (`tests/test_phase3b_validation.py`).
- Model seeds: `random_state=20261218` throughout `src/phase3b/models.py`.
- Supplementary extraction is deterministic (`tests/test_phase3b_outputs.py`).

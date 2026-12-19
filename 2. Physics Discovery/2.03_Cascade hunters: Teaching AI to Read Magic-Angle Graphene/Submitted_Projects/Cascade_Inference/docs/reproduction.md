# Reproduction guide

[Project overview](../README.md) · [Machine-readable manifest](../release/manifest.json) · [Evidence index](../notes/README.md) · [Data terms](../NOTICE.md)

## Choose the scope

| Goal | Command from the repository root | Required inputs |
| --- | --- | --- |
| Verify the software, documentation and published counts | `make check` | Locked environment and a Git checkout |
| Regenerate the comparison table and eight main figures | `make figures` | Locked environment and tracked files only |
| Exercise the simulator, workers, analysis and format checks | `make test` | Git checkout and complete pinned theory. One test also needs the verified A4 binary. |
| Run all three in sequence | `make verify` | Same as the tests |
| Check the two existing CSVs and plotting inputs | `make custody` | Original private checkout, historical commits and records |

The ordinary checks never invoke the official blind command, rerun the study, generate a confirmation cohort or score official data. The test suite includes small numerical fixtures and a temporary dummy method. The 240-row submission fixture repeats three synthetic training examples in two orders. It tests transport and serialization. No accuracy estimate comes from that test.

## Environment and inputs

Use a local Git clone on Linux x86-64 with Bash, Git, GNU Make, CPython 3.12.3 and uv 0.9.3 for the verified setup. Python 3.12 is constrained in [pyproject.toml](../pyproject.toml). [uv.lock](../uv.lock) fixes the transitive dependencies, including NumPy 2.5.5 and SciPy 1.18.1. The project uses source modules from the repository root.

```bash
make install
make check
make figures
```

`make install` creates a missing environment using `uv sync --locked --python 3.12.3`. If one exists, it checks compatibility without modifying it. A fresh machine needs network access to the pinned [starter](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d) and packages, or a previously populated local uv cache. For cached installation set `UV_OFFLINE=1`. The Makefile sources [env.sh](../env.sh) in each recipe. It keeps caches and scratch local and limits numerical libraries to a single thread. Use at most two logical CPUs and one job at a time under the [working agreement](../AGENTS.md).

The full [pinned theory subtree](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc/theory) includes IPT and CT-QMC. Both are required by the integrity check even though A4 uses IPT for training. Review source terms before acquisition. The [Makefile](../Makefile) invokes the locked Hugging Face CLI with the exact revision and `--include 'theory/*'` only if the directory is absent. An existing verified mirror can supply the same subtree at `data/$CASCADE_REVISION/theory/`.

```bash
make theory
make verify
```

The expected theory digest is `a611ccb7ca0b0cb56b370b0acbe4cf49a992d55c40dee189aad5cbb87ab4865a`. [The verifier](../evaluation/check.py) hashes relative paths and file digests in order, excluding cache metadata. A mismatch stops verification. Confirm the exact revision and completeness of the mirror before proceeding. The full snapshot and older pre-replacement challenge data are unnecessary for these checks.

**Isolation.** The worker requires Linux Landlock ABI ≥4. Unsupported kernels and restricted containers can fail the worker tests. Preserve the restriction and use a compatible host. A Git archive alone supports figure rendering, but the worker stages committed code from Git. File and figure digests can depend on numerical libraries, CPU and fonts. Preserve mismatches for review.

## What the figures reproduce

The [Phase 2 renderer](../notes/phase2/figures.py) checks counts, weights, paired differences and sign probabilities, then builds the flat comparison table, five PNGs and five SVGs. The [Phase 4 renderer](../release/figures.py) uses the [published plotting subset](../results/curated/phase4/README.md) to recreate three PNGs. The command uses a new directory under `scratch/` and compares all 14 files byte-for-byte with their originals.

The original 240-map synthetic holdout was used once. It cannot be recreated from tracked files without its private key. The aggregate check starts from recorded counts and intervals. The [statistical report](../notes/phase2/report.md) explains paired resampling and the decision rule. No fresh simulations reproduce the original sample.

## Rebuild A4

This is a separate, deterministic training job for an authorized reproduction. The [provenance gate](../scripts/frozen_a4.py) requires a clean full-history `main` checkout with the original freeze and selection commits. A release topic branch, archive or shallow clone without the required ancestry cannot run it. The commands below also work with the original Phase 3 code at `754699e086df35d243d9274e6382092958c629b5` after provisioning the environment and theory. Use a private scratch directory and an absent destination for installation.

```bash
source env.sh
umask 077
mkdir -p scratch
export TMPDIR="$PWD/scratch" UV_OFFLINE=1 HF_HUB_OFFLINE=1
.venv/bin/python -m evaluation.check theory
.venv/bin/python -m scripts.rebuild_a4 --install
sha256sum artifacts/a4/direct_s31.npz
.venv/bin/python -m unittest discover -s tests -p test_submission.py -v
```

The [selected config](../configs/a4/direct.json) fixes seed 31. The [trainer](../scripts/rebuild_a4.py) uses training indices 0–4127 and temperature calibration indices 24000–24239. It verifies SHA-256 `b1ba3d7943a9ee598b4965f4cbbfa0f4b3d04f107b6e195f942074ceabee8f9f` before exclusive installation. Omitting `--install` still trains a fresh copy in scratch. To check an existing binary without training, use only the checksum and fixture test. The [Phase 3 handoff](../notes/phase3/handoff.md) records the original independent rebuild.

## Task 2 official procedure

The [official format](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/submissions/README.md) accepts 240 unique test IDs and the columns `id,theta,eps,w0w1`. A4 emits no sigmas. The lead already executed the single authorized pass. The following records the procedure for a separately authorized reproduction only. It requires the above verified binary, an eligible clean main clone with no attempt or outputs and legitimate access to the full December 15 replacement snapshot, including restricted files.

```bash
source env.sh
umask 077
mkdir -p scratch
# Provision in a fresh, authorized environment with network access.
.venv/bin/hf download omniscale-ai/cascade-hunters --repo-type dataset \
  --revision "$CASCADE_REVISION" --local-dir "$CASCADE_HUNTERS_DATA" --max-workers 2
export TMPDIR="$PWD/scratch" UV_OFFLINE=1 HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.blind --authorized-once
```

[The one-pass script](../scripts/blind.py) reserves the attempt, checks the full snapshot, performs isolated prediction and validates sorted rows against the official ID set and worker outputs. It writes `submission/cascade_hunters.csv` and private receipts. Preserve any existing attempt, including failures. The [original receipt summary](../notes/phase3/handoff.md#local-submission) gives the expected digest. No official score is computed here.

## Tasks 1 and 3 experimental provenance

The historical [fit](../approaches/phase4/run.py) is locked. The post-disclosure release cannot be used for a fresh blinded fit. The original [ledger](../notes/phase4/log.md) lists stage revisions, commands, failed input checks, amendments and disclosure times. For an independent, separately authorized replication using the recorded code, the sequence is as follows.

1. Provision the locked environment, theory and verified A4 artifact on a clean main clone at the fit revision `9ccfd6df7908509db2897e857a85b47f9a4f13c6`. Historical revisions predate the Makefile. Use `source env.sh` and `uv sync --locked --python 3.12.3`. Obtain the pinned [STM inputs](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc/experiment) under `$CASCADE_HUNTERS_DATA/experiment/` with the official CLI. Limit the download to `experiment/wong2020/*`, `experiment/oh2021/*` and `experiment/choi2021natphys/*`. Separate the custodian from the fitting process.
2. With the offline exports and scratch directory above, the custodian runs `.venv/bin/python -m approaches.phase4.prepare`. Only the four [allowlisted panels](../approaches/phase4/prepare.py) enter the fit. Keep the new association file private. The lead runs `.venv/bin/python -m approaches.phase4.run controls` and then `.venv/bin/python -m approaches.phase4.run fit --prepared PREPARATION_ID` using the new preparation job ID. The named commands refer to historical study stages, outside routine release checks.
3. At the fit revision, seal with `.venv/bin/python -m approaches.phase4.seal FIT_ID` using the new fit job ID. Before disclosure, retain and commit the independent seal in that authorized study. Compare its order-independent `paired_sha256` with the [original seal](../notes/phase4/freeze.json). Private assignment order, run IDs and timestamps vary. Record any mismatch. Preserve the historical seal and every attempt.
4. The [reveal code](../approaches/phase4/reveal.py) at `64cd9e8` first linked sealed predictions with references. Any independent disclosure needs its own verified seal and lineage. The original [review configuration](../configs/phase4/review.json) binds the historical inputs, including both failed theory checks. The [original custody review](../notes/phase4/handoff.md#verify-from-the-original-checkout) requires those private jobs. Public plotting uses the derived data above.

## Existing submission files

In the original release checkout, `make custody` verifies ancestry, original scientific sources, recorded output digests and the plot subset. It never calls a predictor. The Task 2 check validates the existing bytes, receipt, schema, finite coordinates, sorted unique IDs and starter parsing. Official roster coverage comes from the original matching digest and Phase 3 validation.

The local packaging command `.venv/bin/python -m release.submissions --prepare-task3` creates `submission/task3.csv` only if missing. It checks the Phase 4 seal and reviewed disclosure hashes and reads the primary match for each of four panel names. The five columns are `dataset,panel,theta,eps,w0w1`. Pair this file with the [experimental interpretation](../notes/phase4/submission-paragraph.md). There is no calibrated experimental sigma. Existing files are never replaced. Keep both CSVs, all private records and all downloaded data outside Git.

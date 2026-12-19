# Experimental protocol v1

## Audit and boundaries

The reference is the [pinned starter](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d), including README, docs/index.md, submissions/README.md, notebook 02 source, io, forward, _pseudo_set, _pseudoexp, baseline and score. The installed package matched the checkout. Python 3.12.3, uv 0.9.3, NumPy 2.5.5 and SciPy 1.18.1 passed offline lock, sync and package checks. No dependency or original data changes.

The [December 15 replacement](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc) supersedes an earlier reproducible test set. All 1,649 non-cache files matched the pinned revision and local Hugging Face metadata (Git blob SHA-1 or LFS SHA-256). The aggregate hashes in evaluation/check.py anchor this local snapshot. These checks rely on the existing verified download. They do not independently authenticate the publisher. Smoke checks found 86 IPT grid entries, nine CT-QMC groups, seven experimental sources with 20 panels, 60 dev and 240 blind directories. Blind checks used counts and byte integrity only.

| Population | Allowed use |
| --- | --- |
| IPT and CT-QMC theory | Public physical references. The challenge permits training from theory. Track any use of QMC as training separately from independent physics checks. |
| Synthetic training | `from src.synthetic import training`, then `sample, label = training(i)`. Record disjoint index ranges for internal splits. Reserve all augmented views of one draw for the same partition. Fit all transforms here. |
| Synthetic tuning | Fixed 60, 20 per level. Compare and select using aggregates. Default cap of 10 complete configuration/seed evaluations per assignment, including ablations. Preregister fewer or agree a different cap before work. Log every look. This is adaptive evidence. |
| Official dev | All 60, 20 per level. Lead runs once per locked finalist as an external diagnostic after selection. No use for fitting, debugging individual cases or reranking. Baseline replication is a harness check. |
| Independent synthetic holdout | Lead only after freeze. One joint evaluation of all locked methods plus baseline on 240 fresh draws, 80 per level. No early peeking or model changes. |
| Official blind | No reads for research or model selection. No runner mode. After separate authorization, run a single frozen pipeline, validate one CSV row per official ID and keep it local under submission/. Submission and public release need explicit authorization. |
| Real measurements | Separate future physics study. Lead strips metadata, source names and measured angles, freezes blind fits from observables before comparison, then checks device consistency and IPT bias against QMC. Do not pool with scored examples. |

Synthetic v1 uses the pinned mirrored IPT grid with replacement, independent SHA-256-derived NumPy streams by split, index and purpose, one of each level/profile pair per shuffled block of 12, and separate measurement randomness. It follows upstream params_for with 0.7–1.3 jitter, Wong low grid, 0.151 maximum filling gap, clipping, broadening, setpoint, distortions and noise. Round through float32 like upstream. The key for holdout is fresh secret entropy per cohort. Identical training indices intentionally reproduce identical maps. Independence concerns realizations, not unseen grid points, devices or new simulator physics. Never reconstruct organizer seeds. Unknown blind overlap cannot be empirically checked.

## Add and evaluate a method

Use a new lowercase slug for a method or hybrid. Internal modules, training scripts and sub-experiments can evolve independently. Preserve old commits and give new configurations new names. For a hybrid, the lead integrates reviewed dependencies under a new namespace with source SHAs and credit. Keep historical versions runnable.

1. After explicit authorization, archive the worktree's local `./GOAL.md` in `notes/<slug>/GOAL.md` as described in AGENTS.md. Commit that snapshot, local tests, training code and `approaches/<slug>/method.py`. Export `build(config, seed, files)` returning a callable `predict(sample)`. Only committed Python files in this approach are staged into prediction. Use local imports such as `from helpers import ...`. Read public theory through cascade_hunters. Use explicit random generators. Avoid Python hash ordering. Build once, keep predictions deterministic and independent of order and other cases.
2. Each sample is a dict of read-only float arrays. Bias (mV) and gate (V) are vectors. didv (nS) and current (nA) have shape (bias, gate). Return one plain dict of finite JSON numbers named theta (degrees), eps and w0w1. Off-grid values are valid. Optionally include all three nonnegative uncertainties theta_sigma, eps_sigma and w0w1_sigma on every row. Reserve stdout for the protocol. Do not log sample data.
3. Under `configs/<slug>/<variant>.json` commit a configuration like the following. The builder receives only params, seed and a filename-to-Path mapping. Optional top-level files maps flat filenames under `artifacts/<slug>/` to full SHA-256 digests. Use only audited, training-derived artifacts and safe formats. Record training code, seeds, command and hashes so the lead can regenerate them. The lead checks provenance before integration.

```json
{"plan":"<hypothesis, comparator and stopping rule or committed note reference>", "seed":31, "params":{}, "files":{}}
```

4. From the clean assigned worktree, replace the example names below. Use the same protocol for each ablation. Run the official baseline once on tuning for comparison. Never use the upstream submission example as inference input.

```bash
source env.sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m evaluation.run tune baseline/official
.venv/bin/python -m evaluation.run tune slug/variant
```

## Evidence and comparison

The runner writes a unique ignored runs directory with a plan, sorted prediction CSVs and a record (including failures). An interrupted plan without a record counts as incomplete. Preserve these files unchanged. While running, keep Git clean. Use `notes/<slug>/<run-id>.md` to complete pending interpretations and limitations. For training, exploratory and failed jobs outside the runner, generate an ID with `.venv/bin/python -c 'import uuid; print(uuid.uuid4().hex)'` and keep this same ledger. Create the plan before computing. Include the following fields.

- ID, UTC start, owner, hypothesis, full Git SHA, data revision, lock digest, command, config, seeds, split and index ranges
- status, wall time and resources, metrics by level, all outputs and digests, missing or excluded observations with reasons
- interpretation, uncertainty, limitations, follow-up, links to preceding trials and departures from the plan

Review records side by side. Require complete status, same dataset, protocol, lock, split and inputs_sha256. Check shared evaluator code is unchanged across commits. For a frozen cohort compare only within the same run. Use paired cases and the same compute budget. Report all planned seeds, exact, near, counts, mean absolute errors, coverage when available, weighted score and runtime. For uncertainty on improvements use paired resampling within each level with the same indices for both methods, recompute the weighted difference and report seed, repetitions and interval. Disclose multiple comparisons and adaptive looks. No rerolling failures or dropping hard examples.

The primary metric is (easy near + 2 × medium near + 3 × hard near) / 6. Near means within 0.02° and one epsilon unit with equal w0/w1. The pinned scorer implements 0.021 and 1.0001 tolerances and strict < 1e-6 equality. Its joint 2σ coverage uses only theta and eps. The wrapper requires full unique ID coverage and consistent schemas before invoking it. Never optimize against numerical slack.

Copy small reviewed aggregate records only into results/curated/<slug>/ with completed interpretation and limitations. Keep negative outcomes in the ledger. Export figures under figures/curated/<slug>/ with a versioned regeneration script, caption, run IDs, sample counts, units, uncertainty definition, readable labels, vector or high-resolution output and citation/license checks. No raw maps, ID-level exports or private keys in Git.

## Lead procedure

Review diffs against the common base, confirm provenance, goals, selection log and tests. Integrate owned paths into main through reviewed commits. Rebuild or verify weights and replay locked tuning results. Reject order-sensitive or non-reproducible outputs. For each selected config run `.venv/bin/python -m evaluation.run dev slug/variant`. Record all outcomes.

Before confirmation, commit `evaluation/freezes/<round>.json` on clean main. Include the reviewed specs, baseline, selection rule, prior exposures and decision threshold. For example:

```json
{"frozen":true,"candidates":["baseline/official","slug/variant"],"decision":"<predeclared primary contrast, thresholds, tie and failure policy>"}
```

Record the resulting full SHA as the freeze. At that exact revision only, run `.venv/bin/python -m evaluation.run holdout round` once. The runner gives all methods the same cases and order, then scores them after prediction. Preserve private.json outside shared access with the frozen SHA and record. It allows private reconstruction via `evaluation.protocol.cases("holdout", key)`. Never commit the key. A new invocation always uses fresh entropy. Account for aborted cohorts. If results influence anything including a new hybrid, mark the old round exploratory for that decision, register a new freeze and require fresh independent confirmation including comparators. Never retry for a better score.

## Enforcement limits

The coordinator checks pinned data, lock and a clean revision. It keeps labels and the ID mapping outside the worker, randomizes transport order, and opens dev answers only after CSV creation. The separate isolated Python worker uses an empty work directory populated with committed method sources, a restricted environment, pickle-free arrays and JSON output. Linux x86-64 Landlock ABI 4+ is required and fails closed. It permits reads of runtime libraries, theory, staged sources and declared files, denies filesystem writes and execution of new binaries, and restricts TCP. The worker is for trusted reviewed code. It cannot ensure scientific honesty, prevent covert channels, filter every OS metadata query or police precomputed contents. Runtime libraries must also be trusted.

Worktrees share a Unix identity and Git object store. Read-only modes, branch checks, private run directories and Codex workspace isolation guard against accidents. The same user could deliberately change modes, access the original snapshot outside prediction, modify code or regenerate public tuning labels. For adversarial evaluation use separate accounts or machines, a sealed evaluator and private key custody. Pause agents before confirmation. Resource and look budgets require human monitoring.

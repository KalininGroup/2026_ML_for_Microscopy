# Microscope Autopilot

A routed agent stack that writes, tests and flies microscope skills on digital twins, and records which model did which step and what it cost.

- **Workshop:** a skill foundry where many cheap model calls write and repair small
  LLM-free control programs ("skills"); every candidate is statically checked
  (allowed imports only, no file/network/process access, blocked scorer methods)
  and then scored in a sandboxed subprocess on a digital twin.
- **Flight:** the winning skill runs alone against the instrument, behind a
  data-driven safety gate, with **no model in the loop** — fast, repeatable, and
  allowed by challenge rules that forbid model calls at run time.
- **Flight recorder:** every model call and instrument command is one row in an
  append-only JSONL ledger: requested model, **served model**, tokens, latency, cost,
  gate verdict. A single-file replay viewer reads it.

Model calls go through Fireworks Nexus Auto (model id `auto`); the ledger keeps the
model that actually served each call, so the "which model did which step" question is
answered with data, not assumptions.

## Results (all measured, commands and seeds in `docs/RESULTS.md`)

| What | Number |
| --- | --- |
| TEM-view challenge 2, `tem-focus-stig` | **99.7** on seeds 1-10 and **99.75** on 100 untouched seeds 121-220 (100 of 100 succeed, 7.6 acquisitions/episode) vs kit baseline 93.6 on seeds 1-10 (9.0 acquisitions). The first foundry version scored 94.6 on seeds 1-10 but 92.48 with two failures on fresh seeds 21-120; the fix and the CTF-fit calibration are in `submissions/tem_align.md` |
| TEM-view challenge 2, `corrector-ronch` | **100** on every seed 1-60 (41.4 / 51.0 acquisitions on seeds 1-10 / 11-20); same file, leaderboard **99.8 / 100.0** as printed by `evaluate.py` on seeds 1-10 / 11-20 (99.85 / 99.95 before rounding); held-out training-range seeds 1301-1350: 99.98 |
| TEM-view challenge 5 (sample/instrument/beam), leave-one-out on 30 dev series | macro-F1 **93.5** with thresholds re-fitted per fold (100.0 in-sample), vs 50.2 public-baseline reference |
| Routed-vs-pinned, same task and seeds (WP07) | `auto`: best mean 94.5, 8 model calls, USD 0.1848; pinned rows **not measured** — this plan 403s pinned models |
| Foundry run that produced the TEM winner | 15 model calls, USD 0.3861, served mix deepseek x9 / glm x5 / kimi x1 |

## Run

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,llm,science]"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m autopilot demo --seed 1
```

(On macOS or Linux use `.venv/bin/python`.)

- `viewer/index.html`: open in a browser, drop `viewer/sample.jsonl` in — timeline by
  step kind, per-model table, flight scores, blocked commands. No network requests.
- Challenge submissions: `submissions/tem_align.py` (challenge 2),
  `submissions/sib_predictions.csv` + `submissions/sib_rules.md` (challenge 5).
- Set `FIREWORKS_API_KEY` in `.env` (never committed) for live model calls; everything
  else runs offline.

## Layout

```
AGENTS.md            operating rules for the coding agent
PROGRESS.md          status, blockers, summary
DECISIONS.md         every unattended choice, with why
config/roles.toml    roles and the model each one uses
config/prices.toml   sourced price table (USD per 1M tokens)
docs/                architecture, build plan, boards, model roster, results, submissions
src/autopilot/       ledger, router, safety gate, flight controller, instruments, foundry, evals
submissions/         challenge submissions and their explanations
viewer/              single-file replay viewer + sample ledger
tests/               offline tests + twin tests, skipped without vendor/
```

## Limits

Simulated instruments only; research and training use. The mock microscope is a toy
for tests, not physics. Mock numbers are never reported as instrument results. A
challenge-5 score on simulator data is not proof a method works on real data. No
score on the hidden test splits is claimed — only what was measured here, with the
command next to it.

## Results files

The scorer's raw output for the challenge 2 numbers above is in `results/` (final runs, the
calibration measurements, and the independent check of Dec 17 that found the focus failures).

## Dataset Provenance & Visual Bridges

An isolated sidecar script (`scripts/ingest_phage_sources.py`, completely separate from `submissions/tem_align.py`) audits five phage and ruminant-metagenome reference cohorts (19 accessions) against ENA, NCBI, and JGI IMG/VR with a hard 8 s per-request timeout and an `--offline` fallback. Raw sequence files are never committed (`data/phage_raw/` is git-ignored); if local FASTA/FASTQ/JSON files are placed in `data/phage_raw/`, the script computes exact GC%, length distribution (including N50), 6-mer entropy, and 12/22 bp repeat-motif density.

![Phage and metagenome reference cohorts — dataset provenance and ingestion audit](docs/figures/phage_landscape.png)

Audited manifest: `results/phage_datasets_manifest.json` (18/19 metadata OK from ENA Portal API, 1/19 IMG/VR v4 portal-reachable requiring bulk JGI download; total wall time 15.14 s):

| Cohort | Accessions | Audit status | Measured volume / counts (from API metadata) |
| --- | --- | --- | --- |
| IMG/VR v4 | `IMGVR_UViG_3300018494_000083` | 1/1 portal reachable (bulk download) | Local raw FASTA not yet dropped in `data/phage_raw/` |
| ENA assemblies | `PRJEB103316`, `PRJEB103709` | 2/2 metadata OK | 177.9 GB across 867 sampled ENA analyses |
| SPIRE assemblies | `PRJEB94183`, `PRJEB91800`, `PRJEB91474` | 3/3 metadata OK | 233.7 GB across 771 sampled ENA analyses |
| Goat/deer short reads | `SRR14556454`, `SRR14556460`, `SRR14556491`, `SRR14556495`, `SRR14556505`, `SRR14556516`, `SRR12529367` | 7/7 metadata OK | 29.7 GB · 230,955,838 reads · 69.13 Gbp (Illumina NovaSeq 6000) |
| Hanwoo cattle nanopore | `PRJNA1522089`, `SRR40466148`–`SRR40466152` | 6/6 metadata OK (5 runs + 1 BioProject) | 338.8 GB · 337,348,723 reads · 366.67 Gbp (ONT PromethION/MinION) |

Re-run live or offline:

```
.venv\Scripts\python.exe scripts\ingest_phage_sources.py --timeout 8
.venv\Scripts\python.exe scripts\ingest_phage_sources.py --offline
```

**JGI acknowledgment:** sequence data were produced by the US Department of Energy Joint Genome Institute, http://www.jgi.doe.gov/, in collaboration with the user community.

## Licence

Code in this repository is released under the MIT licence (see `LICENSE`). TEM-view and its
hackathon kit are by Roberto dos Reis (Advanced-EM); they keep their own licences and are not
included here (`vendor/` is not committed). The focus fallback in `submissions/tem_align.py`
adapts the kit's `baseline_submission.py` under the TEM-view hackathon licence.

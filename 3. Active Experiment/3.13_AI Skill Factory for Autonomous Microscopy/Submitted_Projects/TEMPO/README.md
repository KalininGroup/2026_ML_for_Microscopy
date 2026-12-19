# TEMPO: An AI Skill Factory for Autonomous Electron Microscopy

Entry for Challenge 3.13 (AI skill factory for autonomous microscopy) of the 3rd Machine Learning for Microscopy
Hackathon. [Challenge description](https://github.com/christophys/MLM3_Challenges/tree/main/skill_factory)

**Team:** Akshat Mittal, Vivek Manik Warkad and Arnav Goel
Department of Materials Science and Engineering, Indian Institute of Technology Kanpur, India

TEMPO (Transmission Electron Microscopy Procedure Optimization) develops microscope procedures on the EDMORE TEM
digital twin and exports them as plain Python files that run with no language model. A model proposes numeric
decisions. The twin's measurements decide whether a proposal is kept.

Everything reported here is a **development measurement on a simulator**. We have no held-out score and no result
from a real microscope.

If you have two minutes:

```bash
./run.sh              # offline replay of a recorded failure -> repair, integrity checks, skill export (no key, no simulator)
./FINAL_VERIFY.sh     # recomputes every number in this README from the raw logs (about 10 s)
open dashboard/TEMPO-Dashboard.html
open paper/TEMPO-Summary.pdf
```

## Why we built it

A TEM can record an image in a second. Deciding what to measure next, and noticing that the last measurement
should not be trusted, is what takes an operator's time. Language models can write plausible control code, but a
plausible autofocus that moves the stage the wrong way is worse than no autofocus. So we did not let the model
judge its own work. In TEMPO the model writes small numeric functions and bounded settings, a validator and a
known-answer oracle filter them, the official grader runs them on the twin, and promotion follows fixed rules.

## How the factory works

```mermaid
flowchart LR
    A[Task spec<br/>goal, units, limits] --> B[LLM proposal<br/>numeric kernel or bounded setting]
    B --> C[Validation<br/>AST allow-list, known-answer oracle]
    C -- rejected, 0 s twin time --> F
    C --> D[Twin run<br/>official grader on EDMORE]
    D --> E[Measurements<br/>errors, frames, seconds, exceptions]
    E -- pass --> G[Regression check and<br/>deterministic promotion]
    E -- fail --> F[Failure diagnosis<br/>rule-based codes with evidence]
    F --> B
    G --> H[Standalone export<br/>skills/*.py, no LLM, no network]
    G --> M[(Experiment memory<br/>prompts, replies, tokens, lineage)]
    M --> B
```

The split between model and code is deliberate:

| Step | Who does it | Where |
|---|---|---|
| Task specification, units, safety bounds | written by us | `factory/specs.py`, `prompts/` |
| Numeric kernel (`choose(xs, ys)`) or bounded parameter choice | **LLM** | `factory/loop.py`, `factory/providers.py` |
| Syntax allow-list, behavioural de-duplication, known-answer oracle | deterministic | `factory/sandbox.py`, `factory/kernel_checks.py` |
| Image acquisition, registration, travel limits, rollback | human-written adapters | `factory/adapters/` |
| Execution and grading | unmodified official grader on the twin | `factory/simulator.py` |
| Failure classification | rules over measured fields | `factory/diagnosis.py` |
| Repair proposal (optionally with model-ranked hypotheses) | **LLM** | `prompts/repair.txt`, `prompts/diagnose.txt` |
| Promotion, regression gate, stopping, budget | deterministic | `factory/promotion.py`, `factory/budget.py` |
| Export with static contract check | deterministic | `factory/exporter.py` |

Each candidate is stored with its prompt, the model reply, model id, token counts, estimated cost, twin seconds,
diagnosis, parent candidate and benchmark revision. A run can be interrupted and resumed, and a cost cap is
enforced by a ledger that reserves the worst case before each call.

## One repair, start to finish

This is a recorded experiment (`experiments/pilot/`), replayed by `python3 -m factory demo`.

Our eucentric-height controller estimates the Z error from the image shift between two tilted frames. On
development seeds 4 to 6 it passed twice. On seed 6 the specimen was already close to focus, the two frames had
too little contrast for a reliable correlation peak, and the controller refused to move: `No reliable initial
parallax`. The height error stayed at 0.5425 µm against a limit of 0.5 µm.

The factory sent the three numerical outcomes and the allowed settings to Claude (`claude-sonnet-5`, 369 input
tokens). The reply was eight tokens: `[5, -6]`, meaning one retry at 5 mrad tilt and −6 µm defocus before any
stage move. The setting was checked against the allowed sets and the controller was run again on the same seeds.

| | seed 4 | seed 5 | seed 6 | passes | task score |
|---|---|---|---|---|---|
| Baseline | +0.0291 µm | −0.0387 µm | **0.5425 µm, no move** | 2/3 | 0.6530 |
| With the proposed retry | +0.0273 µm | −0.0410 µm | **+0.0089 µm** | 3/3 | 0.9782 |

Promotion was decided by `factory/promotion.py`, not by the model. We want to be exact about what this shows.
It is a three-seed pilot. The model chose two integers from sets we defined. The pilot was separate from the final
height controller, and the source of that pilot controller was not archived. It shows the loop working on a real
measurement failure. It does not show a model inventing a control method.

## What the model wrote and what we wrote

**None of the five files in `skills/` contains model-written code.** We say this first because the challenge is
about LLM-developed skills and a reader should not have to dig for it.

- In the first phase of the project the factory generated numeric kernels for all five tasks with 14 API calls.
  First drafts failed for four of the five tasks and were repaired from oracle or simulator feedback. Those repair
  prompts included hints written by us, so we call them guided repairs.
- The fifteenth call is the height retry above.
- We then engineered the final controllers and the particle detector ourselves, using the factory to run, log and
  compare candidates. The current C2 fix was produced by a calibration routine in the factory with no model call.
- On 17 December we re-ran the recorded model replies through the current factory on the current public benchmark
  (`python3 -m factory demo --live-twin --profile public --task T`). The model-written autofocus kernel was
  rejected three times before the twin (empty reply, forbidden syntax, oracle), and the fourth attempt passed 3/3
  with a score of 0.9806. The model-written height kernel passed 3/3 at 0.9791 on its first attempt. The C2 kernel
  is rejected by the oracle because it encodes the old benchmark's target. The raster run could not be evaluated on
  our 4 GB test machine and is recorded as a simulator failure, not a candidate failure. Logs:
  `experiments/tempo_20261217/factory_loop_public/`.

AI assistance: Claude models were used through the API inside the factory (all calls logged) and as coding and
writing assistants during engineering, documentation and preparation of the presentation material. Assistant
token usage outside the factory was not logged. The team directed the work, ran the experiments and is responsible
for every claim here. Full table: `docs/PROVENANCE.md`.

## The five skills

| Task | Method | Pass limit |
|---|---|---|
| `tem_autofocus` | contrast minimum over an adaptive 13 to 14 frame series of relative defocus steps, with a local quadratic fit | \|defocus\| < 50 nm |
| `eucentric_height` | parallax between a tilt pair gives the Z error; several contrast conditions, confidence and travel guards | \|error\| < 0.5 µm |
| `center_c2_aperture` | moves the aperture until the beam stops walking when the intensity changes; median of pairwise slopes over six settings, bounded steps, rollback | metric < 0.01 |
| `find_particles` | background-corrected segmentation, closing of broken contours, size and aspect filters, registration to the start frame | F1 ≥ 0.6 |
| `raster_count` | two registered overlapping fields, stitched at detection level, then counted | count error ≤ 15 % |

Each file exposes `SKILL` and `run(microscope, **params)` and imports only AutoScript, NumPy, SciPy and
scikit-image. `./FINAL_VERIFY.sh` checks this statically and loads all five with the official evaluator.

## Measured results

Two benchmark revisions appear below. We keep them apart because the grader changed during the hackathon.

| Task | Historical benchmark, release V5 (six sessions) | Current public benchmark, release V5.1-public |
|---|---|---|
| `tem_autofocus` | 18/18 | 60/60, largest error 9.6 nm |
| `eucentric_height` | 18/18 | 60/60, largest error 0.03 µm |
| `center_c2_aperture` | 18/18 | 60/60, largest metric 0.0010 |
| `find_particles` | 18/18 | 3/3, development seeds 1–3 |
| `raster_count` | 18/18 | 60/60, largest count error 2.9 % |

- For the four tasks with 60 runs, the current-benchmark column covers every development seed from 1 to 60, each task run on its own
  (`results/compat_runs.csv`). These seeds were also used during development on the older benchmark, so this is a
  wider development check and not an unseen test.
- Historical benchmark = MLM3_Challenges `d6834ac` with EDMORE `82263a1`. Current = MLM3_Challenges `2286959`
  with EDMORE `aaf8d5f` (public `main`, inspected and re-checked 17 December 2026).
- Release V5 on the historical benchmark: 90/90 clean checks in six fresh five-task sessions, mean official
  development score 0.979852. The score is success rate divided by (1 + run time / 300 s), so most of the gap to 1
  is run time.
- Particle detector, old (V4) against new (V5) on 72 matched surveys (60 isolated scenes and 12 repeats taken after
  other tasks had run): mean F1 0.7921 to 0.8955, minimum 0.5556 to 0.7750, surveys above the 0.6 limit 67/72 to
  72/72. The cost: recall of small round particles fell from 96.6 % to 88.7 %. A higher F1 does not raise the
  official score once the limit is passed; we made the change for margin.
- On the four session schedules that V4 and V5 share, V5 averaged 0.979498 and V4 0.979848. V5 is not faster. We
  adopted it for the F1 margin.

### The benchmark changed, and one skill broke

On 16 December the grader started the C2 task with the beam on the condenser lens axis (commit `0a7f657`). Our C2
skill had learned that a centred aperture shows a walk of (1600, −1200) nm per unit of intensity, which was true of
the older twin. On the new one a centred aperture shows no walk. The old file scored 0/9 and stopped 5.7 µm from
the centre every time. The factory diagnosed a biased fixed point, measured the walk of a centred aperture on both
twins using ground truth (allowed during development), changed the one target constant, and re-evaluated: 24/24 at
first, and 60/60 once we ran every development seed on the public benchmark. The new file fails on the old benchmark (0/9), so the constant is tied to the revision.

We looked for a way around that. In TEM mode the fixed walk and the aperture offset are indistinguishable in the
twin's beam model. In STEM mode the fixed term disappears, so we tested whether the Ronchigram disc could locate
the aperture centre independently. It could not: hidden projector and rotation-centre offsets shift the disc, and
the estimate missed by 0.09 to 0.19 on the public twin and 1.6 to 3.2 on the old one, against a limit of 0.01
(three seeds each, `experiments/tempo_20261217/c2_adaptive/`). We therefore ship the file that matches the current
public grader and keep the other in `releases/V5/`. Details and the one-line switch: `docs/COMPATIBILITY.md`.

### Follow-up on particle detection

The original compatibility study ran out of memory on the 4096-pixel survey frame.
After preparing the paper and dashboard, we ran all five skills together on a Mac
with `bash FINAL_VERIFY.sh --sim`. All five passed development seeds 1–3, including
[particle detection](results/public_smoke.json). This small check overlaps the
60-seed study for the other four tasks. It does not establish held-out performance.

## Development log summary

Per task, for the LLM-driven phase (all calls `claude-sonnet-5`, Anthropic Messages API):

| Task | LLM iterations | LLM calls | Tokens in / out | Est. cost | Twin time, LLM phase | Failed attempts and cause | Final success (historical / current) |
|---|---:|---:|---:|---:|---:|---|---|
| `tem_autofocus` | 4 | 4 | 4 249 / 6 591 | $0.0744 | 166.7 s | empty reply at token cap; nested function; oracle (frame budget) | 18/18 / 60/60 |
| `eucentric_height` | 1 + 1 pilot | 2 | 745 / 402 | $0.0055 | 89.2 s | pilot baseline: no reliable parallax on seed 6 | 18/18 / 60/60 |
| `center_c2_aperture` | 3 | 3 | 2 438 / 1 624 | $0.0211 | 141.8 s | sign error; outlier handling; later the benchmark change | 18/18 / 60/60 |
| `find_particles` | 2 + 2 parameter | 4 | 1 932 / 749 | $0.0114 | 371.1 s | oracle (aspect boundary); two parameter repairs made F1 worse | 18/18 / 3/3 |
| `raster_count` | 2 | 2 | 1 426 / 1 080 | $0.0137 | 120.8 s | oracle mismatch | 18/18 / 60/60 |
| **Total** | | **15** | **10 790 / 10 446** | **$0.126** | | | |

Token counts are measured. Dollar amounts are estimates at $2 and $10 per million input and output tokens; we have
no billed figure. Twin time for the later engineering phases, the full per-candidate history and every failed
attempt are in `docs/DEVELOPMENT_LOG.md`, `docs/PROVENANCE.md` and `results/`.

## Running it

**Offline (Python 3.10 or newer, no packages, no key).**

```bash
./run.sh                               # doctor, integrity checks, repair demo, export to export/skills
python3 -m factory demo                # the recorded failure -> repair traces, deterministic stages re-executed
python3 -m factory replay              # replays every recorded factory run and re-judges each candidate
python3 -m factory lineage --run-dir experiments/tempo_20261217/factory_loop_public/demo-tem_autofocus-public-2286959-20261217-203915
python3 -m unittest discover -s tests -t .
```

**With the simulator** (about 1.5 GB, Python 3.13 recommended):

```bash
PYTHON=python3.13 ./setup.sh           # clones both benchmark revisions at fixed commits, builds upstream/.venv
./FINAL_VERIFY.sh --sim                # all five skills on the public benchmark, development seeds 1-3
./FINAL_VERIFY.sh --compat             # C2 on both revisions, find_particles on the public benchmark
python3 -m factory evaluate --skills skills --profile public --first-seed 1 --seeds 3
python3 -m factory demo --live-twin --profile public --task tem_autofocus   # recorded model replies, live twin
```

**Live generation and repair** (needs your own Anthropic key in `.env`; every command has a cost cap):

```bash
cp .env.example .env                   # add ANTHROPIC_API_KEY, never commit this file
python3 -m factory generate --task eucentric_height --dry-run        # prints the prompt and the plan, spends nothing
./run.sh live eucentric_height         # one generate/repair loop, capped at $0.50
python3 -m factory ablation --pilot    # prints the plan for the one-shot / feedback / diagnosis / full comparison
python3 -m factory ablation --pilot --live                           # runs it, capped at $1.00 in total
```

The live commands have been exercised here with recorded replies and with a local stub of the API
(`tests/test_live_transport.py`). They have not been run against the real API since the first phase, and the
comparison table in `results/comparison_AE.csv` marks those arms as not run. Step-by-step notes for macOS:
`docs/RUN_ON_MAC.md`.

## Reproducibility

- `SHA256SUMS` covers every file. `releases/` holds V4, V5 and V5.1-public with their own hash lists; `skills/` is
  V5.1-public.
- `./FINAL_VERIFY.sh` recomputes the headline numbers from raw session files and fails if any differ.
- Every live result stores the benchmark commits it ran against. Package versions are pinned in
  `requirements-sim.txt`.
- Seed policy, enforced in code: development seeds 1 to 60 only. Seeds 1001 to 1020 are refused. Seeds 201 to 220
  were used in an early phase (201 to 206 were run) and are not presented as unseen evidence.
- The factory itself uses only the Python standard library.

## Repository layout

```
skills/        the five exported skills (release V5.1-public)
factory/       the factory: loop, providers, sandbox, oracle, simulator backends, diagnosis, promotion, export
prompts/       prompt templates, historical ones verbatim
experiments/   raw evidence: model calls, twin sessions, compatibility study, 17 December runs
results/       tables regenerated from experiments/ (provenance, model usage, comparisons)
releases/      V4, V5 and V5.1-public skill sets with hashes
compat/        benchmark revision profiles and the C2 calibration probe
docs/          architecture, development log, provenance, compatibility, repair traces, limitations
dashboard/     TEMPO-Dashboard.html (single offline file) and its template
paper/         TEMPO-Summary.pdf and .tex (one page)
tests/         unit and integration tests
tools/         verification and packaging scripts
```

Some folder and file names inside `experiments/` use the project's earlier working names (PARALLAX, MICRA,
"Refined", "Control V4", "Vision V5"). We left them unchanged so that the recorded hashes still match.

## Limitations

- Simulator only. Constants such as the C2 gain, the tilt-axis angle and the particle size scales were fitted on
  the twin and should be expected to need recalibration elsewhere.
- All seeds are reused development seeds (1 to 60) on the benchmark's own specimens. There is no
  independent test.
- The C2 target depends on the benchmark revision, and we could not find an observable that removes the dependence.
- `find_particles` has only three current public development runs.
- The model's role is narrow: numeric kernels and bounded settings inside adapters we wrote. Whole-skill
  generation is not implemented.
- No live model call has been made through the current factory code. The four-way comparison is implemented and
  not run.
- The sandbox for model-written code is a set of precautions, not a security boundary.

More in `docs/LIMITATIONS.md`.

## Disclosure

The factory calls and assistant use are described above. External code: the EDMORE twin and the MLM3_Challenges
grader are cloned by `setup.sh` at fixed commits and are not redistributed here. The skills call the vendor
AutoScript client shipped with EDMORE.

## References

1. C. Koch, M. Kumar, M. Zhao. Challenge 3.13: AI skill factory for autonomous microscopy. MLM3_Challenges,
   https://github.com/christophys/MLM3_Challenges
2. EDMORE TEM digital twin, https://github.com/ben-mengz/EDMORE
3. 3rd Machine Learning for Microscopy Hackathon, https://kaliningroup.github.io/mic_hackathon_3/
4. Anthropic Messages API, https://docs.anthropic.com/en/api/messages
5. A. J. Koster et al., "Automated microscopy for electron tomography", Ultramicroscopy 46 (1992) 207-227
   (image-shift based focus and eucentricity measurement).
6. S. van der Walt et al., "scikit-image: image processing in Python", PeerJ 2 (2014) e453.

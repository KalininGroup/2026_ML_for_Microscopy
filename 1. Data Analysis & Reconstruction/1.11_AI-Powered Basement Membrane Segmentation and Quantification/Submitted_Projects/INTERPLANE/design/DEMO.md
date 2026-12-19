# Demo guide: an autonomous run that corrects basal-lamina segmentation errors

**The brief** asks for automated segmentation of basement membranes in TEM and SBF-SEM of human
lung, with thickness, continuity and interruptions measured automatically.
**The answer this harness gives:** a harness researchers can use that reliably helps correct
segmentation errors. An agent tries documented corrections, informed by the scarce SBF-SEM volume.
The harness scores each one against the same pipeline without it, keeps only what helps every
region, and reports the measurements before and after. You can watch every step live, and every
step is recorded.

- **Watch:** `uv run python -m interplane serve`, open
  `http://127.0.0.1:8788/microscopy?collection=<lung collection>&view=study`, press **Start run**.
- **Record:** `uvx --with playwright python scripts/record_demo.py --trials 4` clicks Start run
  and records the real run as it happens. Output goes to `design/demo/`: a `.webm` file, one
  screenshot per step, and `steps.json` with captions and timestamps.
- Demo media stays out of git because it shows unpublished NOMAD images (data owners: Sara Timm,
  Charité; Christoph Koch, HU Berlin).

## 1 · Who does what

```mermaid
flowchart LR
  R([Researcher]) -- "Start run · trial budget" --> UI[Study view]
  UI -- "POST /api/harness/agent/start" --> A[Agent<br/>Claude Code, model role<br/>headless, study tools only]
  A -- "MCP tools" --> H{{Harness contract}}
  H --> REG[(Correction registry<br/>config/corrections.json)]
  H --> LIT[Valency MCP Bond<br/>literature, via Codex CLI]
  H --> NAV[SBF-SEM navigation<br/>registered planes 0025–0031]
  H --> EV[Evaluator<br/>training folds · held-out once]
  EV --> M[Image models<br/>joint heads, retraining]
  EV --> MO[Morphology<br/>thickness · continuity · interruptions]
  H --> L[(Ledger<br/>hash-chained events)]
  L -- "live: progress, trials, scores" --> UI
```

- **Image models read pixels.** The agent never sees an image or a drawing, only measurements.
- **The agent decides** what to try next, and must say why before every call.
- **The harness enforces and scores:** registered corrections only, the trial budget, a pass rule
  (every region improves), and one held-out score per frozen correction.
- **The ledger records everything:** every call, every trial start, every retraining epoch and
  every score. The Study view polls it, so what you see is what was recorded.

### The loop: 2D → 3D → 2D

```mermaid
flowchart LR
  subgraph TEM["2D · TEM (46 fields, 9 annotated)"]
    U["uncertainties<br/>where the segmentation struggles"]
  end
  subgraph SBF["3D · SBF-SEM block (7 registered planes)"]
    E["evidence<br/>drawn run lengths · floor"]
    S["sbf_sites<br/>gaps · short runs in 0031"]
    F["follow<br/>site → plane: closed / open,<br/>present / absent"]
  end
  subgraph BACK["back to 2D"]
    T["trial<br/>registered correction,<br/>5 training folds"]
    SUB["submit_rule<br/>held-out once"]
    C["apply_to_collection<br/>all 46 fields"]
  end
  U --> E --> S --> F --> T --> SUB --> C
  LIT["literature<br/>Valency"] -.-> T
  F -.-> D["report_discovery<br/>to the researcher"]
```

The agent navigates through the tools; it never looks at an image. Each 3D step returns
measurements the harness computed, with an outcome the harness derived, and each one can be cited
as evidence for a trial.

## 2 · The contract an autonomous run uses

| Verb | The agent sends | The harness does | Guarantee |
|---|---|---|---|
| `corrections` | nothing | Returns the registry: each correction, its range, citation and conditions | Anything not listed is refused |
| `evidence` | nothing | Registers the 7 SBF-SEM planes and measures run lengths of the expert 0031 drawing | Computed once, stored in the ledger, citable as `sbf` or `sbf.fragment_floor` |
| `trial` | `kind`, `params`, `rationale` (≤ 400 characters), `evidence` | Scores the correction on every leave-one-region-out training fold, against the same pipeline without it | Budgeted. Every result carries a header with inputs, model hashes, thresholds, registry hash and commit |
| `trials` | nothing | Lists every trial with its header | Earlier runs are visible, so they aren't repeated blindly |
| `submit_rule` | `trial`, `rationale` | Freezes the correction (SHA-256), then scores the held-out regions once | Only trials that **pass** (worst region improves). One score per digest. Two submissions per study |
| `evaluations` | nothing | Returns held-out results with measurements per field | Read-only |
| `uncertainties` | nothing | Measures the existing segmentation's recurring problems per field: pieces, pieces under 1 µm and their share of the course, interruptions | From predictions only; no drawing is read. Citable as `uncertainties` |
| `sbf_sites` | nothing | Lists the gaps (two drawn runs ending within 1 µm) and short runs (< 1 µm) of the expert drawing in SBF-SEM plane 0031 | Fixed site ids; outcome definitions published with them |
| `follow` | `site`, `plane`, `rationale` | Carries the site into a registered plane and measures segmented membrane in a 70 nm corridor | The harness derives the outcome (gap closed / partial / open / lost; short run present / absent). Budgeted; citable `fol-…` |
| `literature` | `query`, `rationale` | Searches PubMed, arXiv, bioRxiv and medRxiv through Valency MCP Bond | Three per study; refuses local ids; citable `lit-…` receipt |
| `report_discovery` | `observation`, `evidence` | Records a pattern no registered correction can address | Needs cited evidence; goes to the researcher's inbox; changes nothing |
| `apply_to_collection` | `trial` | Applies a held-out-scored correction to all 46 TEM fields and measures each | Only frozen, held-out-scored corrections; once per digest |

The last six verbs are built and tested (`tests/test_reliability.py`) but have not yet been used in a
recorded run.

```mermaid
sequenceDiagram
  participant A as Agent
  participant H as Harness
  participant E as Evaluator
  participant L as Ledger
  A->>H: corrections, evidence, trials
  H-->>A: registry · SBF-SEM floor 476 nm · earlier trials
  loop at most N trials
    A->>H: trial(kind, params, rationale, evidence)
    H->>L: trial_started
    H->>E: score 5 training folds, correction vs control
    E-->>L: progress (fold, retraining epoch)
    E-->>H: mean and worst-fold Dice change
    H->>L: trial (headed record)
    H-->>A: result · Passes or Fails
  end
  A->>H: submit_rule(best passing trial)
  H->>L: freeze (sha256)
  H->>E: held-out regions, once
  E-->>H: Dice + thickness, continuity, interruptions per field
  H->>L: evaluated
  H-->>A: held-out result
  A-->>A: report (five sentences)
```

## 3 · Only documented corrections

`config/corrections.json` is the registry. The harness refuses anything else (`tests/test_reliability.py`).

| Correction | What it does | Documented basis | Acceptable only if |
|---|---|---|---|
| Hysteresis (`extend_logit`) | A weaker pixel joins only if it connects to a confident detection | Canny 1986 | It adds only pixels the model scored; the value is fixed before held-out scoring |
| Minimum size (`min_fragment_nm`) | Removes pieces shorter than L | Area opening, Vincent 1994 | L comes from evidence outside the test images (here, SBF-SEM run lengths); removed pieces are shown |
| Retraining with SBF-SEM (`sbf_planes`) | Retrains every region's model with the expert-drawn SBF-SEM plane added | Supervised domain adaptation (Roels 2019; Bermúdez-Chacón 2019) | Labels are human annotations; no held-out TEM is used in training |
| *Switch, off by default:* propagated labels | Propagates the 0031 drawing to neighbouring planes for training | Pseudo-labelling, Lee 2013 | Training only; shown for review; recorded in headers |

**Literature.** The citations come from reviews run with **Valency MCP Bond** (`https://mcp.valency.io/`),
called through the Codex CLI in the earlier harness: bounded searches of titles and abstracts, a
receipt per search and a screening decision per paper (`archive/docs/progress/literature/` in the
sandbox repository). Autonomous runs now call it through the `literature` verb (three searches per
study, through the same Codex CLI connection). Each search is a citable receipt in the ledger, and
queries containing field, plane, site or record ids are refused, because the data are unpublished.

**Refused:** bridging gaps geometrically (it fabricates the interruptions being measured), editing
measurements, and tuning on held-out images.

```mermaid
flowchart TD
  T[trial request] --> Q1{In the registry<br/>and in range?}
  Q1 -- no --> X1[Refused · nothing scored]
  Q1 -- yes --> Q2{Budget left?}
  Q2 -- no --> X2[Refused · ask the researcher]
  Q2 -- yes --> S[Score 5 training folds<br/>correction vs control]
  S --> V{Worst fold improved?}
  V -- no --> F[Fails · cannot be submitted]
  V -- yes --> P[Passes · eligible]
  P --> SUB[submit_rule]
  SUB --> Z{Digest already scored?}
  Z -- yes --> RE[Stored score returned<br/>no submission spent]
  Z -- no --> HO[Freeze · score held-out once]
```

## 4 · What is measured

`interplane/morphology.py` measures each image on the full native field. The segmentation says
where the membrane runs; thickness comes from the image itself.

| Measurement | Definition |
|---|---|
| Length (µm) | Length of the segmented centre line (thinned mask; diagonal steps count √2) |
| Thickness (nm) | Full width at half depth of the electron-dense dip across the membrane, every 200 nm along it. Stations below the noise floor (contrast/MAD < 3) are counted but not measured |
| Interruptions per 10 µm | Pairs of centre-line ends on different pieces that are each other's nearest end within 1 µm (`max_gap_nm` in the vocabulary) |
| Interruption error | The absolute difference from the same measurement on the expert drawing, averaged by region |

The drawings are incomplete, and their width is the brush, not the membrane. So the
interruption count and the length on the drawing are the references. Thickness on the drawing is
read from the same image, along the drawn course.

## 5 · The recorded runs

Each run is real: Claude Code in the model role, started with **Start run**, recorded as it
happened. Retraining models are content-addressed, so a retraining trial already computed loads
from cache in seconds; the `registry-2` recording shows it training live.

| Study · run | Trials | Turns · time · cost | Submitted | Held-out Dice | Interruption error / 10 µm | Media |
|---|---|---|---|---|---|---|
| `registry-2` · `run-7c5d5f9c4d` | 4 | 10 · 883 s · $0.38 | hysteresis 0.5 · 476 nm | 48.8 → 49.4 (+0.55) | 16.7 → 1.6 | `.state/archive/demo-registry-2-live-retrain/` (live retraining, 13 min) |
| `registry-4` · `run-889bb10f34` | 4 | 10 · 63 s · $0.26 | hysteresis 0.5 · 476 nm | 48.8 → 49.4 (+0.55) | 16.7 → 1.6 | `.state/archive/demo-registry-4/` |
| `registry-5` · `run-d96ce178a0` | 2 of 4 | 8 · 47 s · $0.17 | 476 nm only | 48.8 → 47.9 (**−0.94**) | 16.7 → 1.7 | `.state/archive/demo-registry-5/` |
| `registry-6` · `run-78f68e34c8` | 4 | — | hysteresis 0.5 · 476 nm | +0.55 | 16.7 → 1.6 | `.state/archive/demo-registry-6/` |
| `registry-7` · `run-285ef4a1b5` | 4 (other order) | — | hysteresis 0.5 · 476 nm | +0.55 | 16.7 → 1.6 | `.state/archive/demo-registry-7/` |
| `registry-8` · `run-243944fe2b` | 2 of 4 | — | 476 nm only | −0.94 | 16.7 → 1.7 | `.state/archive/demo-registry-8/` |

**Repeatability.** In six recorded runs with the same brief, the agent found the best correction in
four and stopped early with the minimum size alone in two. Retraining with SBF-SEM was tried in all
six and rejected every time. Whatever the agent chose, the harness scored it the same way, and the
interruption error fell from 16.7 to 1.6–1.7 per 10 µm. (Turns and cost for runs 6–8 were not read
back from their logs.)

**The `registry-5` recording, frame by frame** (`steps.json` in its folder):

| Time | Frame | What you see | Contract |
|---|---|---|---|
| 0:02 | `01-study` | Study view, idle | — |
| 0:11 | `02-first-step` | Start run pressed; the agent reads the registry | `agent/start`, `corrections` |
| 0:17 | `03-live-01` | It reads the SBF-SEM evidence (floor 476 nm) and earlier trials (none) | `evidence`, `trials` |
| 0:23 | `04-live-02` | Trial 1, minimum size 476 nm; the status bar follows each fold | `trial` → `trial_started`, `progress`, `trial` |
| 0:28–0:34 | `05`, `06` | Trial 2, retraining with SBF-SEM 0031; fails (worst fold −0.41) | `trial` |
| 0:55 | `07-finished` | The agent submits trial 1 and writes its report | `submit_rule` → `freeze`, `evaluated` |
| 0:57 | `08-held-out` | Held-out Dice and measurements, before → after, with the drawing | `evaluations` |
| 0:59 | `09-ledger` | Every call, trial start and score, in order | `feed` |
| 1:02 | `10-field-T17` | T17 with the correction: red removed, green added | overlay |
| 1:05 | `11-field-T46` | T46: most of the faint membrane removed with the fragments | overlay |

| Run | # | Correction | Mean Dice change | Worst region | Verdict |
|---|---|---|---|---|---|
| `registry-4` | 1 | Minimum size 476 nm | +1.15 | +0.34 | Passes |
| | 2 | Hysteresis 1 · 476 nm | +1.29 | +0.86 | Passes |
| | 3 | Hysteresis 0.5 · 476 nm | +2.10 | +1.74 | **Submitted** |
| | 4 | Retrain with SBF-SEM 0031 | −0.16 | −0.41 | Fails |
| `registry-5` | 1 | Minimum size 476 nm | +1.15 | +0.34 | **Submitted** |
| | 2 | Retrain with SBF-SEM 0031 | −0.16 | −0.41 | Fails |

**Why the runs differ.** In `registry-5` the agent ran no hysteresis trial, because "no evidence
sets a value for it", and stopped after two trials. The harness allowed either choice and scored
each one honestly. The minimum size alone passed on training but lost Dice on held-out images.

## 6 · What it changed, on held-out images

Each submitted correction was frozen (SHA-256), then scored once on regions never used to choose it.

| | Before | Hysteresis 0.5 · 476 nm (`367308cac8ae`) | 476 nm only (`8f0eb869b22c`) |
|---|---|---|---|
| **Interruption error against the drawing** | **16.7 per 10 µm** | **1.6** | **1.7** |
| Dice (five equal-weight regions) | 48.8% | 49.4% (+0.55) | 47.9% (−0.94) |

| Field | Dice change (0.5 · 476 / 476) | Interruptions / 10 µm, before → 0.5 · 476 (drawn) | Length µm, before → 0.5 · 476 / 476 (drawn) |
|---|---|---|---|
| T17 | +9.44 / +11.03 | 33.9 → 2.1 (2.4) | 21.9 → 14.1 / 11.9 (16.4) |
| T28 | +2.47 / −0.23 | 8.0 → 2.2 (0) | 41.2 → 41.3 / 36.9 (42.9) |
| T39 | +3.69 / +3.39 | 15.1 → 3.3 (0) | 43.0 → 39.4 / 31.0 (30.0) |
| T05 | −1.37 / +0.06 | 5.6 → 1.8 (0.8) | 169.6 → 192.8 / 155.7 (124.8) |
| **T46** | **−10.94 / −17.74** | 50.5 → 0 (0) | **7.1 → 2.6 / 1.1 (13.9)** |

**What this shows:**
- The uncorrected segmentation reports 10–20× more interruptions than the experts drew. Both
  corrections bring the count close to the drawing in 8 of 9 fields. For a study that counts
  interruptions, this is the error that matters.
- **Hysteresis is what keeps the course.** Without it, the minimum size removes more true
  membrane (T46 keeps 1.1 of 13.9 µm), and Dice falls. With it, Dice rises slightly.
- **The failure is visible.** Region T40 gets worse in both runs, and both reports say so.
- **Retraining with SBF-SEM labels was tried and rejected** in every run. It made 4 of 5 regions
  worse, so the harness wouldn't let it reach the held-out images.

## 7 · Reliability: what is tested

| Guarantee | Test |
|---|---|
| Only registered corrections, in range, are scored | `test_only_registered_corrections_are_accepted` |
| Propagated labels are off unless switched on | `test_propagated_labels_are_off_by_default` |
| Trials are budgeted and announce their progress | `test_trials_are_budgeted_and_announce_progress` |
| Failing corrections can't reach held-out images | `test_rejected_corrections_cannot_reach_held_out` |
| Held-out images are scored once per digest | `test_held_out_is_scored_once_per_digest` |
| One run at a time; runs are listed | `test_agent_runs_are_listed_and_only_one_runs_at_a_time` |
| An unexpected fault answers its call and is recorded | `test_unexpected_faults_answer_the_call_and_are_recorded` |
| Trials cite evidence fields or earlier trials; unknown citations are refused | `test_trials_may_cite_evidence_fields_and_earlier_trials` |
| A correction that empties a field is scored, not crashed | `test_region_mean_skips_undefined_precision` |
| Measurements are right on known geometry | `tests/test_morphology.py` |

Three faults were found by watching live runs and are now covered by tests:
- a tool error was answered without its request id, so the agent waited forever;
- a name clash stopped retraining trials from running;
- citing an earlier trial as evidence was refused (`registry-3`), and the refusal was cut off in
  the step card. Earlier trials are now citable, and refusals are shown in full.

## 8 · Limits

- Nine drawn fields in five regions, one SBF-SEM sample, one drawn plane. Effects are measured
  with equal region weights, and no confidence interval is claimed.
- Retraining from source reproduces the saved models to within 0.002 points of Dice, not bit for
  bit, so retraining corrections are always compared with a control retrained in the same run.
- The SBF-SEM evidence is translation-only registration plus run lengths on one drawing. The
  per-site 3D tracker (`counterparts`, `step`) is not built, and autonomous runs can't call it.

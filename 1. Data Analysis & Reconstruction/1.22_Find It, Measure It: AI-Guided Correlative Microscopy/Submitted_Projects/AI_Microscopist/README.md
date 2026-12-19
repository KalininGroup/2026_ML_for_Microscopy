# Find It, Measure It: AI-guided correlative microscopy (SEM · 4Q-BSD · EDS · AFM/FIRE)

This project has two parts.

- **Correlative engine** (`src/correlative_engine.py`). It registers every open-format export into shared
  micrometre coordinates. It then:
  - reconstructs topography from the 4-quadrant BSD detector;
  - scores that topography against AFM;
  - separates topographic from compositional contrast;
  - proposes candidate ROIs, each with an uncertainty score.
- **Claude agent** (`src/agent_microscopist.py`). It drives the engine through five tools in a closed loop. It
  looks at the survey, quantifies where BSD misreads composition as relief, zooms into the ambiguous spots, and
  logs a validated, ranked plan for the next AFM, FIRE or EDS measurement.

All results below come from runs saved in `outputs/`, so the figures and traces can be read without an API key.

## Setup and commands

```bash
# tested with Python 3.13.5 (macOS, arm64); pinned minimums in requirements.txt
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
# data: "Hackathon 3 - Quantum Design Challenge/" at the project root (.fsexp files are ignored)

.venv/bin/python scripts/01_audit_data.py            # file layout, shapes, sidecar keys -> outputs/audit/
.venv/bin/python scripts/02_run_engine.py            # engine on all samples/fields     -> outputs/<sample>/<field>/
.venv/bin/python scripts/04_make_figures.py          # figures + summary table (no API) -> outputs/figures/

# agent (needs credentials: `ant auth login`, or export ANTHROPIC_API_KEY)
.venv/bin/python src/agent_microscopist.py --sample brass                         # claude-sonnet-5-5, quick test
.venv/bin/python src/agent_microscopist.py --sample all --model claude-opus-5-5   # full runs
.venv/bin/python scripts/03_evaluate_find_it.py --run-agent --repeats 2           # blind ROI recovery (Nb3Sn), 2 runs
.venv/bin/python scripts/03_evaluate_find_it.py                                   # re-score every blind run on disk, no API
.venv/bin/python src/agent_microscopist.py --sample brass --model claude-opus-5-5 --tag query_cu_relief \
    --query "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"   # Task 3
.venv/bin/python scripts/05_make_slides.py           # slide deck -> deliverables/ (PDF + PPTX)
.venv/bin/python scripts/06_make_summary_doc.py      # 2-page project summary -> deliverables/ (PDF + DOCX)

# offline tests (no API key, ~7 s; data-dependent tests skip if the dataset is absent)
.venv/bin/python -m unittest discover -s tests -v
```

**Tests:** `tests/test_correlative.py` has 29 tests, and all 29 pass (`Ran 29 tests in ~7 s, OK`, none skipped
with the dataset present). They cover:
- Frame world↔pixel round-trips and `frame_from_sidecar`;
- registration on a synthetic crop with a known offset, each of the four acceptance gates, and the nominal
  σ = 10 µm fallback;
- blind-mode isolation: no afm20 channel, registration spec or note is visible;
- prompt construction, including rejecting `--query` together with `--blind`;
- the plan validator: the closed-loop gate, coordinate bounds, modality FOV limits, evidence normalisation,
  out-of-field warnings, and the check that it never mutates its input.

Engine runtime:
- **Per field:** the Nb3Sn 60 µm field, the slowest, takes about 135 s (the 4000² SE image is 2×2-binned).
- **Agent run:** 7–9 turns, about 2–3 min of API time.

## Architecture

```
 open exports (TIFF/NPY/NPZ/CSV + JSON sidecars)
          │  frame_from_sidecar(): xStart/xEnd/yStart/yEnd -> world-um Frame per channel
          ▼
 ┌──────────────────────── correlative_engine.py ────────────────────────┐
 │ registration: masked FFT-NCC over all shifts, coarse->fine, scale     │
 │   sweep, parabolic sub-pixel peak, 2x2-tile sigma; accept only if ALL │
 │   gates pass (z, NCC, peak ratio, method agreement), else keep        │
 │   nominal stage coords with sigma = 10 um                             │
 │ topography: BSD quadrant asymmetry -> slopes (physics model + ridge,  │
 │   4-fold spatial-block CV) -> Frankot-Chellappa height -> vs AFM      │
 │   (R2, RMSE, <1 um band-pass, trace/retrace noise floor)              │
 │ composition: BSD sum minus topography-predictable part; EDS window    │
 │   net counts, Poisson sigma, peak ID with Si-escape/sum-peak flags    │
 │ attribution map: none / composition / topography / mixed              │
 │ ROIs: multi-modal detectors -> metrics, uncertainty components,       │
 │   priority = interest x (0.35 + 0.65 x uncertainty)                   │
 └───────────────────────────────┬───────────────────────────────────────┘
                                 │ CorrelativeToolbox (JSON + PNG)
 ┌───────────────────────── agent_microscopist.py ───────────────────────┐
 │ Claude (Messages API, manual tool loop, streaming, adaptive thinking, │
 │ strict tools, prompt caching on tools + system + rolling messages,    │
 │ server-side refusal fallback)                                         │
 │  1 list_available_channels   -> fields, FOVs, pixels, registration    │
 │  2 get_survey_composite_png  -> labelled multi-channel survey (image) │
 │  3 compare_bsd_vs_afm_residuals -> metrics, "misread" regions, PNG    │
 │  4 inspect_roi_crop (>=2x)   -> hi-res crop, stats, EDS spectrum      │
 │  5 log_next_measurement_plan -> validated ranked plan (gated on 3+4)  │
 └───────────────────────────────┬───────────────────────────────────────┘
                                 ▼
  outputs/agent_runs/<run>/ trace.json · plan.json · overlay.png · report.md · tool PNGs
```

`log_next_measurement_plan` rejects a plan in any of these cases:
- the residual comparison and at least two crops have not been done;
- a coordinate lies outside every field, or outside the field the agent explicitly named (each recommendation may
  carry an optional `field`; otherwise it is inferred from the coordinates);
- a field of view doesn't suit the modality (AFM/FIRE 0.2–100 µm, EDS 1–700 µm);
- a justification is shorter than 60 characters, or no evidence channel resolves to a real channel or map;
- the ranks are not 1…N.

It warns, without rejecting, when a box extends past its field (with the share of the box that has no data), on
unknown ROI ids, on slow scans, and on AFM proposals smaller than 2σ where AFM registration failed. Evidence names
are normalised before matching: case, spaces/hyphens vs underscores, parenthetical remarks and `<field> <channel>`
prefixes, so "ring1 EDS spectrum (Si/Ta)" resolves to `ring1_200um:eds_spectrum`. The validator writes a copy and
never mutates the model's input.

**Blind mode** removes the hidden channels, their registration spec and every field or channel note that mentions
them, before any analysis runs. A private output directory keeps them out of shared outputs.
`03_evaluate_find_it.py` scans each blind trace case-insensitively for `afm20` and excludes any run that mentions it.

**Disclosure.** The first blind run (`…_blind_eval_20261217-202818`) failed that check. A field note reading
"AFM60/AFM20 relief…" reached the agent, telling it that a 20 µm AFM existed, though not where. My original leak
check was case-sensitive and missed it. That run is still shown in the table, flagged and excluded from the
aggregate. The two repeat runs pass the check.

### Registration acceptance gates

A registration is accepted only if **all four** gates pass (`REG_*` constants in `correlative_engine.py`):

| gate | threshold | what it guards against |
|---|---|---|
| peak z | ≥ 6.0 robust σ above the NCC-map background | a peak that is not distinctive |
| coarse peak NCC | ≥ 0.12 | a distinctive peak between two dissimilar images (no real similarity) |
| peak ratio | ≥ 1.05 vs the best secondary peak | repetitive textures (many near-equal peaks) |
| method agreement | gradmag and highpass within 3 coarse px, unless z ≥ 10 | a peak produced by one image representation only |

Otherwise the nominal stage coordinates are kept, with σ = 10 µm. Example: the 700 µm wire overview EDS reaches z = 8.2
and ratio 2.9, but fails two gates. Its coarse NCC is 0.061, and the methods disagree by 66.5 µm (highpass finds no
significant peak, z = 3.5). I checked whether relaxing the NCC gate would help: it would not. The gradmag coarse peak
sits at (0.33, 0.21) µm, less than one 2.2 µm coarse pixel, so the nominal frames already agree at that resolution.
The fine stage then wanders to (3.6, −2.6) µm on an NCC of 0.018, which is noise. Relaxing the gate would accept that
noise, so the overview stays at nominal coordinates.

## Results

### Registration and BSD-vs-AFM topography (`outputs/figures/summary_table.md`)

| sample (primary field) | registrations accepted | BSD-height R² vs AFM | RMSE (nm) | instrument SfS R² | AFM noise floor (nm) | AFM overlap misread as relief | agent crops / recs | agent cost (opus) |
|---|---|---|---|---|---|---|---|---|
| brass (main) | 3/3 | **0.898** | 11.9 | 0.910 (scale 0.71) | 10.9 | 3.2 % | 3 / 6 | $0.53 |
| polymer (fine) | 5/6 (EDS rejected) | 0.458 | 9.0 | 0.480 | 15.0 | 0.3 % | 5 / 5 | $0.62 |
| nb3sn_wire (60 µm) | 3/4 (AFM60 rejected) | n/a (no BSD quadrants) | – | – | – | – | 5 / 5 | $0.52 |

**Brass**
- AFM→SEM shift is (10.66, −6.08) µm, scale 1.02, z = 20.8, σ = 0.095 µm. Our solution is within 2.4 µm of the
  provided feature-aligned anchor; the nominal stage coordinates were off by 10 µm.
- BSD height reaches R² = 0.90 with RMSE ≈ 1.1× the AFM trace/retrace noise. That matches the instrument's
  shape-from-shading and has the correct height scale (1.01 vs 0.71).
- Topography explains 58 % of the BSD-sum variance. After removing it, BSD does **not** track the Cu/Zn phases seen
  by EDS (r = 0.02 with Zn fraction). That fits the one-unit Z difference between Cu and Zn.

**Topography leakage into BSD composition.** The topography regression uses isotropic quadrant features (|w|, |w|²,
div w) and signed/anisotropic ones (u, v, uv, u², v²), at two scales. Leakage is measured as the correlation between
|corrected composition| and AFM slope magnitude, both overall and matrix-only (the steepest 2 % of AFM slope, dilated
by 0.5 µm, excluded).

| field | variance explained by topography (isotropic → + anisotropic) | leak corr, overall (raw → isotropic → + aniso) | leak corr, matrix only (raw → corrected) | excluded |
|---|---|---|---|---|
| brass | 0.554 → 0.581 | 0.706 → 0.566 → 0.532 | 0.164 → 0.194 | 8 % |
| polymer fine | 0.408 → 0.417 | 0.578 → 0.421 → 0.424 | 0.323 → 0.335 | 14 % |
| polymer broad | 0.346 → 0.466 | 0.293 → 0.256 → 0.291 | 0.321 → 0.353 | 19 % |

- **What the anisotropic terms do:** they raise the explained variance but barely change the leakage (brass a
  little better, polymer broad slightly worse).
- **Where brass leakage lives:** most of it (0.53) is on the pit walls, 8 % of the overlap. In the matrix it is
  about 0.19, and the regression does not reduce it further. That residual most plausibly comes from polishing
  scratches, which carry both slope and real BSD contrast.
- **No real composition removed:** the BSD-vs-EDS cross-check is unchanged (0.022 → 0.020).

**Polymer**
- AFM and FIRE register to BSD with z > 20.
- The polymer EDS has too little signal to register (z = 4.9). The agent noticed this on its own and treated the EDS
  as unregistered.

**Nb3Sn**
- EDS registers to SE with z = 31.8.
- **The 20 µm AFM registers directly to SE:** d = (−5.26, −18.70) µm, scale 1.0, coarse NCC 0.60, z = 11.3, peak
  ratio 1.62, σ = 0.11 µm. The diagonal groove in the AFM20 lands on the SE crack at about (−12, −44) µm.
  - Earlier versions chained AFM20 → AFM60 → SE. That failed because AFM60 itself can't be registered.
  - The stage frame is off by about 19 µm, more than my early search windows covered.
- **The 60 µm AFM still can't be registered.** It was tried against SE and against the registered AFM20, at
  scales 0.5–2.0, and never exceeded z = 5.4. Its bundle-scale relief is about 1.5–2× larger than SE/EDS, so it
  keeps nominal coordinates (σ = 10 µm).
  - In v2 the agent proposed a full 60 µm AFM re-scan to recalibrate it.
  - It also placed an EDS proposal inside the registered AFM20 footprint.

### What the agent proposed (v2 runs; `outputs/figures/*_3_agent_boxes.png`, `outputs/agent_runs/*_v2_*/report.md`)

**Brass**
1. AFM over the pit, where misread region M1 (+43.5 nm mean, 98.8 nm max AFM−BSD) sits.
2. EDS spectrum imaging of the BSD-dark pit floor (composition z down to −27).
3. FIRE on the +60 nm protrusion ROI 9, which shows no BSD or EDS contrast.
4. EDS on the top-priority ROI 5 (+41 nm protrusion).
5. AFM across the Cu/Zn lamellae that BSD cannot see (r = 0.02 with Zn fraction).
6. EDS on the replica pit in the separate survey field (flagged as partly outside the field).

**Polymer**
- FIRE on the broad field, where BSD-vs-AFM RMSE is 4.2× the noise floor and 7 % of the overlap is a composition
  misread.
- FIRE on the engine's highest-priority BSD-bright particles outside the fine-field AFM.
- EDS on BSD-bright disks that sit in AFM depressions.
- AFM and FIRE on an isolated soft domain (FIRE stiffness about 13k vs 60k; attribution 100 % composition).

**Nb3Sn**
- EDS spectrum imaging of the Ta-enriched blob in an SE pit (ROI 1).
- A full 60 µm AFM re-scan to recalibrate the unregistrable AFM60.
- EDS spectrum imaging plus AFM on the ring1 barrier (strong Nb signal, no Ta map).
- EDS inside the registered AFM20 footprint to test Sn distribution in the filaments.

The Sonnet 5.5 smoke test on brass ($0.23, 5 crops) reached the same top targets as Opus: the pit wall and
protrusion ROI 9. Opus wrote longer, more specific justifications (13 k vs 7.6 k output tokens).

### Blind "Find It" on Nb3Sn (`scripts/03_evaluate_find_it.py`, `outputs/evaluation/`)

The 20 µm AFM channels, their registration spec and every note mentioning them were hidden. Every method chose one
20 µm box inside the 60 µm field.

**Ground truth** is the hidden scan's **registered** frame (AFM20 → SE, σ = 0.11 µm): x −15.85…4.19, y −48.45…−28.41 µm.
The stage-nominal frame is off by (−5.3, −18.7) µm and is shown for reference only.

**Defects** are phase-boundary pixels (Otsu Nb/Cu EDS edge ± 0.5 µm) with |SE high-pass z| > 2.5.

| method | IoU w/ GT | centre dist (µm) | defect capture | defect enrichment | capture pctile vs random |
|---|---|---|---|---|---|
| random (expectation, N = 5000) | 0.163 | 15.4 | 0.113 | 0.99 | – |
| uniform 3×3 grid (mean tile) | 0.093 | 21.7 | 0.111 | 1.00 | – |
| SE-variance heuristic | 0.165 | 14.0 | 0.119 | 1.04 | 66.5 |
| correlative engine only (ROI priority) | 0.013 | 21.7 | 0.103 | 0.96 | 31.8 |
| **engine + Claude agent, blind run 1 (opus, $0.47)** | 0.025 | 20.5 | 0.102 | 0.92 | 30.0 |
| **engine + Claude agent, blind run 2 (opus, $0.34)** | 0.081 | 16.8 | 0.102 | 0.89 | 30.0 |
| agent, mean of the 2 leak-free runs | 0.053 | 18.6 | 0.102 | 0.90 | – |
| ~~first blind run (leaked: excluded)~~ | 0.032 | 20.6 | 0.119 | 1.04 | 66.8 |
| (reference) the hidden GT box itself | 1.000 | 0.0 | 0.103 | 0.90 | 33.7 |
| (reference) stage-nominal box of the hidden scan | 0.025 | 19.4 | 0.112 | 0.98 | 54.6 |

**The agent did not recover the operator's site**, and it does worse than a random box (mean IoU 0.05 vs 0.16).
- **Consistent choice:** both leak-free runs placed the 20 µm AFM on the Ta-spot / crack cluster at the field's left
  edge. Their box centres are within 2.7 µm of each other, and the engine-only baseline picks the same area.
- **What the operator chose:** the true GT box sits on a clean interior bundle region. Its defect enrichment is 0.90
  (34th percentile against random boxes): fewer boundary defects than average, not more.
- **The two goals differ:** the operator's 20 µm scan looks like a representative-microstructure measurement, while
  the agent and engine look for anomalies. So this benchmark measures agreement with the operator's intent, and that
  intent was not defect-driven.
- **SE-variance tie:** the SE-variance heuristic happens to overlap the GT about as well as random (0.165).
- **Defect capture separates nothing:** all methods sit between 0.10 and 0.12 against a field mean of 0.11. The 60 µm
  field is statistically homogeneous.
- **Effect of the GT correction:** with the stage-nominal GT used earlier, every non-random method scored IoU ≈ 0.
  With the registered GT, the random expectation rises to 0.16 (the GT is now more central), and the agent's boxes
  overlap it slightly.

We report this as a negative result. A fair "Find It" benchmark needs a ground truth defined by an independent
measurement of the target (for example, defects confirmed at high resolution), not by where an operator scanned.

### Natural-Language Task Steering (Task 3 Demo)

`--query "<request>"` appends an operator request to the task prompt. The agent must restate it as measurable
criteria from engine channels, and then pick, rank and justify measurements against those criteria. The request is
also written into the overlay title and the report header. `--query` cannot be combined with `--blind`: the CLI
exits with an error, and `task_prompt` raises an error. A steering prompt would contaminate the blind benchmark.

Demo run: `outputs/agent_runs/brass_opus-5-5_query_cu_relief_20261217-234843/`, with claude-opus-5-5.
- Query: *"Find Cu-rich regions with notable surface relief and recommend where to measure roughness"*.
- Cost and size: 7 turns, 9 tool calls, $0.58. The plan was accepted with no validator warnings.

![Task 3](outputs/figures/brass_5_task3_query.png)

The agent turned the request into two checks:
- **Cu-rich:** EDS Zn-rich phase mask ≈ 0, or Zn fraction ≲ 0.34 (the field spans 0.317–0.405, 5th–95th
  percentile), plus positive Cu net-count z.
- **Notable relief:** more than 21.7 nm, which is 2× the AFM trace/retrace noise floor.

We checked each box against the engine's EDS phase map (49 % of the field is Zn-rich):

| rank | target | modality | Zn-rich fraction in box |
|---|---|---|---|
| 1 | −193 nm pit in the Cu-rich region (ROI 23), 10 µm | AFM, 20 nm px | 0.20 |
| 2 | +59.5 nm protrusion in the middle Cu band (ROI 9; Cu z +4.9), 3 µm | AFM, 6 nm px | 0.01 |
| 3 | strip deliberately straddling the Cu/Zn boundary, for phase-resolved Rq | AFM, 20 nm px | 0.45 |
| 4 | ROI 5 protrusion: Cu matrix or low-Z particle? | EDS SI | 0.19 |
| 5 | second pit in the SE-only survey field (composition unknown) | EDS SI | n/a (survey field, not drawn) |

What changed relative to the default brass plan:
- **What did not change:** the locations overlap heavily (pit, ROI 9, ROI 5). Those were already the strongest
  anomalies, so the steering mostly changed how the plan treats them, not where it looks.
- **What did change:**
  - Modality and resolution: ROI 9 moved from a FIRE map to a 6 nm-pixel AFM roughness scan, and rose from rank 3
    to rank 2.
  - The pit-floor EDS proposal was dropped.
  - A dedicated two-phase roughness strip was added.
  - Every justification is now written against the Cu-rich and relief criteria.

The agent also stated a limit it could not get past. The existing Rq difference (13.1 nm Cu-rich vs 9.94 nm Zn-rich)
is below the 10.86 nm noise floor, so "is the Cu-rich phase rougher?" cannot be answered from current data. That is
why it added proposal 3.

### Token spend and caching

| run | turns | output tok | cache write | cache read | uncached input | cost |
|---|---|---|---|---|---|---|
| brass, sonnet-5-5 (smoke test) | 6 | 7.6 k | 56 k | 119 k | 14 | $0.23 |
| brass, opus-5-5 (v2) | 6 | 13.0 k | 51 k | 79 k | 14 | $0.53 |
| polymer, opus-5-5 (v2) | 8 | 11.9 k | 67 k | 223 k | 18 | $0.62 |
| nb3sn_wire, opus-5-5 (v2) | 8 | 10.7 k | 53 k | 189 k | 18 | $0.52 |
| nb3sn_wire blind run 1, opus-5-5 | 8 | 12.1 k | 40 k | 149 k | 18 | $0.47 |
| nb3sn_wire blind run 2, opus-5-5 | 6 | 9.7 k | 25 k | 87 k | 14 | $0.34 |
| brass Task 3 query demo, opus-5-5 | 7 | 12.5 k | 61 k | 141 k | 16 | $0.58 |

Superseded v1 runs, from before the registration and validator fixes, are kept in `outputs/agent_runs/_superseded_v1/`.

The tool block and system prompt are byte-stable, so the second and third samples read that prefix from cache from
their first turn. The rolling top-level breakpoint caches the growing image history: more than 99.9 % of input
tokens were cache reads or writes.

## Limitations and failure modes

**Scan drift and scale errors**
- Registration is translation plus a single isotropic scale. It has no drift, shear or non-linear scanner model.
- The Nb3Sn 60 µm AFM fails registration exactly that way: relief features look 1.5–2× larger than in SE/EDS. We
  keep nominal coordinates with σ = 10 µm instead of forcing a wrong match, and any AFM60-derived number inherits
  that uncertainty. The 20 µm AFM, by contrast, registers directly to SE.
- Stage frames can be off by tens of µm: AFM20 by 19 µm, brass AFM by 10 µm. Search windows must not be capped
  below that. An earlier AFM20 → AFM60 chain hid the problem.
- AFM slow-scan line artefacts show up as horizontal residual bands in the polymer broad field. `level_afm` reduces
  but does not remove them.

**BSD shadowing and steep walls**
- On the brass pit (≈370 nm deep, tip half-angle 35°), BSD-vs-AFM residuals reach ±100 nm. The pit walls also
  carry most of the remaining composition↔slope leakage: 0.53 overall vs 0.19 in the matrix. Detector shadowing, tip
  convolution and composition-driven quadrant asymmetry all overlap there.
- The attribution map labels this "mixed" rather than resolving it, which is the honest answer, and the agent's top
  brass proposal targets it.
- BSD topography is weak on the polymer: R² 0.46, with low quadrant contrast at low Z.

**Unaligned edge regions**
- Outside the AFM footprint, BSD height cannot be checked (the "B#" regions). Those regions get a model-predicted
  uncertainty only.
- Resampling leaves NaN margins at field edges. ROI coverage fractions record this, but crops near the edges show
  partial data.

**Weak or absent signal**
- Polymer EDS cannot be registered (z = 4.9).
- The wire set has no BSD quadrants, so topography vs composition there relies on AFM at nominal coordinates plus
  SE/EDS co-location.
- Stored EDS maps for wire and polymer are max-normalised intensities, not counts.

**EDS physics and identification**
- Element numbers are window integrals with a linear background, not standards-based quantification.
- The interaction volume (~0.5–2 µm) is comparable to many ROIs.
- Peak IDs can be ambiguous (e.g. 3.69 keV Ca Kα vs K Kβ). Escape and sum peaks are flagged heuristically.

**Agent**
- The model reads PNGs downsampled to about 1.5 k px, so sub-pixel detail must come from the numeric tool output.
- Proposals are only as good as the engine's ROI detectors and the registration σ.
- The blind benchmark shows the agent optimises for scientific anomaly, not for imitating the operator.
- Agent runs are not deterministic, and plans vary between runs.
- Validator warnings are accepted, not rejected: an unrecognised evidence channel (after normalisation), or a box
  partly outside its field.
- Two blind repeats are too few to estimate run-to-run variance properly. The two box centres differ by 2.7 µm.

## Repository map

| path | content |
|---|---|
| `scripts/01_audit_data.py` | data audit → `outputs/audit/` |
| `src/correlative_engine.py` | registration, topography, composition, ROIs, rendering, `CorrelativeToolbox` |
| `scripts/02_run_engine.py` | runs the engine tools for every field → `outputs/<sample>/<field>/` |
| `src/agent_microscopist.py` | Claude closed-loop agent → `outputs/agent_runs/` |
| `scripts/03_evaluate_find_it.py` | blind ROI recovery and baselines → `outputs/evaluation/` |
| `scripts/04_make_figures.py` | submission figures and summary table → `outputs/figures/` |
| `scripts/05_make_slides.py` | builds the 6-slide deck → `deliverables/Find_It_Measure_It_Slides.{pdf,pptx}` |
| `scripts/06_make_summary_doc.py` | builds the 2-page summary → `deliverables/Find_It_Measure_It_Project_Summary.{pdf,docx}` |
| `tests/test_correlative.py` | 29 offline unit tests (no API key) |
| `deliverables/` | slide deck (PDF, PPTX), per-slide preview PNGs, 2-page project summary (PDF, DOCX) |
| `SLIDES.md` | outline and bullet points for the 6 submission slides |
| `requirements.txt`, `.gitignore` | dependencies; excludes the raw dataset, venv, caches and superseded runs |

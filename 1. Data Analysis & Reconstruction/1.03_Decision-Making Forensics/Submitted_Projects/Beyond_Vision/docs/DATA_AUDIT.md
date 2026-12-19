# Data Audit — Challenge 1.3 Decision-Making Forensics

- **Audit date:** 2026-12-15 (hackathon day 1)
- **Reproduce with:** `python scripts/audit_data.py` → prints everything below and writes `reports/data_audit_summary.json`
- **Note of 2026-12-16 (review round 3, D-040):** the numbers below and `reports/data_audit_summary.json` come from the run of 2026-12-15. The script has since been restricted: it drops the protected fields of `gpt2` and of steps 70–99 on loading, so a rerun covers the two all-step consistency checks of §0 (third row of the table) on steps 0–69 of set A only, and it refuses to overwrite the summary. It has not been run since the change.
- **Environment:** Python 3.13.7, numpy 2.4.4, scipy 1.17.1, igor2 0.5.17 (Intel macOS)

Status labels used in this document: **[V]** verified by code, **[O]** stated in official material, **[P]** preliminary observation (hypothesis-generating only), **[?]** unresolved.

## 0. What was and was not looked at

To protect later evaluation, label-dependent diagnostics in this audit were restricted **before they were run** to:

- candidate-set A (see §3), **steps 0–69 only** ("DEV");
- no analysis relating a selection to a patch property for `gpt_decision_trace_2` or for LOCKED steps, **beyond the exposures listed below** (wording corrected after review point R1; the v0.1 text said "no label-dependent statistic at all", which the table below contradicted).

Exposure of locked data that did happen:

| Exposure | Scope | Why |
|---|---|---|
| Histogram of `selected_candidate` index, range of `position`, first 8 positions | all 100 steps, all 10 traces | initial schema dump, before the split was fixed |
| Top-1 accuracy of the notebook's mean-intensity reward on `simulated_decision_trace_3` | all 100 steps | reproduction of a number already published in the official notebook |
| `selected_patch == patches[selected_candidate]`, recorded position == recovered position | all steps, all traces | consistency checks that output only booleans |
| Range check `0 <= selected_candidate < 20` inside `dmf.io.load_trace` (added 2026-12-15 after review round 2, which pointed it out) | all 100 steps of every trace, each time candidates or DEV labels were loaded, until the round-2 fix | a pass/fail validation with no output; no value was extracted or used. Since the fix, candidate loading reads only the `patches` field and label validation covers only the requested steps. Unpickling a trace file always loads its full records into memory: the protection is logical (which values the code looks at), not cryptographic |

None of these relate a selection to a patch property on locked steps.

## 1. Inventory [V]

| File | Bytes | SHA-256 (first 16) |
|---|---|---|
| `scan_main_0000.ibw` | 1,696,224 | `0188e3ca896afd9f` |
| `gpt_decision_trace_0.pkl` | 3,273,699 | `ec3ac3b8f3f43efe` |
| `gpt_decision_trace_1.pkl` | 3,273,699 | `405070f786220aa7` |
| `gpt_decision_trace_2.pkl` | 3,273,699 | `24cf673a74442a88` |
| `simulated_decision_trace_0.pkl` | 3,437,838 | `ec1502722c1081e8` |
| `simulated_decision_trace_1.pkl` | 3,437,838 | `929d041ea3e037e6` |
| `simulated_decision_trace_2.pkl` | 3,437,838 | `098a6299e6bb509b` |
| `simulated_decision_trace_3.pkl` | 3,437,838 | `9b6969fed881ec9b` |
| `simulated_decision_trace_4.pkl` | 3,437,838 | `a9f03dfb9ce22ea9` |
| `simulated_decision_trace_5.pkl` | 3,437,838 | `61e08fb64eb8a0cc` |
| `simulated_decision_trace_6.pkl` | 3,437,838 | `414605db3ba8bed5` |

Full hashes are in `reports/data_audit_summary.json`. 11 research files; no `__MACOSX` residue in `data/`. The original `data.zip` is not in the workspace (only the extracted folder), so the archive itself was not audited.

**Official files present:** `1.3_README.md`, `Introduction.md`, `llm_decision_making.ipynb`, `data/`. Nothing required is missing locally.

## 2. Schema [V]

- Every trace is a `dict` keyed by integer step `0..99`; each step is a `dict`.
- Fields: `patches` (Python list of 20 `ndarray (20,20) float32`), `selected_candidate` (`int`, 0–19), `selected_patch` (`ndarray (20,20)`), `position` (`tuple(int, int)`).
- **Schema difference:** simulated traces additionally carry `score` (`float`); GPT traces do not.
- `score == 1.0` at **all 700** simulated steps. It carries no information. It is still excluded from every model because its availability before the decision is not documented.
- No NaN/Inf. Patch values lie in `[0.00078, 1.0]`.
- `selected_patch` is byte-identical to `patches[selected_candidate]` in all 1,000 steps → `selected_patch` is a pure label echo (leakage if used as an input).
- Counts confirmed: 3 GPT + 7 simulated traces × 100 steps × 20 candidates × 20×20 px.

### Pickle safety [V]

A static opcode scan (no execution) shows the only globals referenced are `numpy._core.multiarray._reconstruct`, `numpy.ndarray`, `numpy.dtype`. All loading goes through an allow-list unpickler that rejects anything else. Note: the files were written with numpy ≥ 2 (`numpy._core`), so they will not load under numpy 1.x.

## 3. The most important structural fact: shared candidate sets [V]

Exact array comparison of all `patches` across traces yields **only two distinct collections of candidate sets**:

| Collection | Traces | Decisions |
|---|---|---|
| **Set A** | `gpt0`, `gpt1`, `simulated0`–`simulated6` (9 traces) | same 100 candidate sets, same step order, same within-set order |
| **Set B** | `gpt2` only | 100 different candidate sets (0 of 100 steps coincide with A) |

Consequences:

1. The dataset contains **200 distinct choice problems**, not 1,000. The 900 decisions on set A are 9 agents answering the same 100 questions.
2. Candidate generation did **not** depend on the agent's previous selections (otherwise 9 different agents could not have received identical sets). Any history dependence must come from the agent, not from the environment.
3. A split "by decision set" is not enough. A step index of set A must be assigned to the same partition **for all nine traces**, otherwise the test candidate set has been seen in training with another agent's label.
4. Two agents can be compared on identical stimuli — a controlled contrast that the brief did not anticipate (see §6).

## 4. Link between patches and the AFM image [V]

Searching channel × orientation × offset on 30 selected patches gives exactly one zero-error mapping, then confirmed on all 4,000 candidates:

```
img   = minmax( Amplitude2.T )            # global min-max over the full 256×256 image, float32
patch = img[ y-10 : y+10, x-10 : x+10 ]   # position = (x, y) = patch centre, 20×20 window
```

- All 4,000 candidate patches (set A + set B) match **exactly one** image window each (0 unresolved, 0 ambiguous), so the `(x, y)` of **every candidate**, not only the selected one, is recoverable from pre-decision information.
- The recorded `position` equals the recovered position of the selected candidate in all 1,000 steps.
- Normalisation is **global**, so absolute brightness is comparable across patches. What GPT was actually shown is a different matter (§7, Q2).
- Only Amplitude2 was used to build patches. The other five channels were **not** part of the stimulus as far as the data shows; they are usable as *explanatory covariates* only with an explicit caveat.

### Image metadata [V from the `.ibw` note]

5 µm × 5 µm scan, 256×256 px (19.6 nm/px, so a patch is ≈ 390 nm), `ImagingMode: PFM Mode`, `DualACMode: 1` (i.e. DART-PFM), scan date 2026-03-02. Channel order in the array is Height, Amplitude1, Amplitude2, Phase1, Phase2, Frequency (wave labels), although the note's acquisition-channel list orders them differently. Visually the amplitude image shows large domains, lamellar (striped) domain bundles, and thin dark lines consistent with domain walls [P — material and physics not confirmed by organisers].

## 5. How candidate sets were generated [V, label-free]

| Property | Set A | Set B |
|---|---|---|
| Centre coordinate range (x and y) | 10 … 245 | 10 … 245 |
| Distribution of centres | uniform (8-bin histograms flat) | uniform |
| Unique positions among 2,000 | 1,968 | 1,965 |
| Expected unique if 2,000 centres are drawn uniformly with replacement from the 236² possible ones | ≈ 1,964 | ≈ 1,964 |
| Duplicates within a step | 0 | 0 |
| Correlation of candidate index with x / y | 0.02 / −0.01 | −0.02 / 0.03 |
| Pairs within a step that overlap spatially | 2.4 % | 2.5 % |
| Mean times a pixel is covered by a candidate | 12.2 | 12.2 |
| Pixels never covered | 2.2 % | 2.4 % |

Interpretation: the data are **consistent with** 20 centres drawn uniformly at random per step, independently across steps and of earlier selections; previously selected locations can be offered again. Flat histograms and shared sets across nine agents support this but do not prove it, and cannot exclude adaptive sampling in `gpt2`'s own run (review point R8).

**Cross-set near-duplication:** 98.3 % of set-B candidates lie within 5 px (Chebyshev) of some set-A candidate (median 2 px); 70 share an exact position. Measured against the candidates actually used for training (set-A DEV, steps 0–69): within 5 px for 94.2 % of A-LOCKED, 95.3 % of B-DEV and 94.7 % of B-LOCKED candidates, and **every** evaluation candidate overlaps at least one training candidate. So every held-out set in this project is "unseen *combinations* of largely already-seen image content" — same-image generalisation, never new image content. Any model able to memorise image locations (kNN, CNN, embeddings, position features) can look as if it generalises when it does not. A single image cannot support claims about other images or samples.

## 6. DEV-only label diagnostics (set A, steps 0–69) [P]

These are hypothesis-generating. Nothing here is a result.

### 6.1 Agreement between agents on identical candidate sets

Number of the 70 DEV steps on which two traces picked the same candidate (chance expectation 3.5):

| | gpt0 | gpt1 | sim0 | sim1 | sim2 | sim3 | sim4 | sim5 | sim6 |
|---|---|---|---|---|---|---|---|---|---|
| **gpt0** | – | **0** | 0 | 0 | 1 | 7 | 0 | 2 | 0 |
| **gpt1** | **0** | – | 4 | 5 | 11 | 2 | 3 | 3 | 3 |
| **sim0** | 0 | 4 | – | 0 | 0 | 1 | 23 | 0 | 14 |
| **sim1** | 0 | 5 | 0 | – | 29 | 0 | 0 | 0 | 4 |
| **sim2** | 1 | 11 | 0 | 29 | – | 0 | 0 | 0 | 5 |
| **sim3** | 7 | 2 | 1 | 0 | 0 | – | 0 | 3 | 0 |
| **sim4** | 0 | 3 | 23 | 0 | 0 | 0 | – | 0 | 22 |
| **sim5** | 2 | 3 | 0 | 0 | 0 | 3 | 0 | – | 4 |
| **sim6** | 0 | 3 | 14 | 4 | 5 | 0 | 22 | 4 | – |

- `gpt0` and `gpt1` saw the same 70 candidate sets and **never chose the same patch**. Under independent uniform choice P(0 of 70) = 0.95⁷⁰ ≈ 2.8 %; under a shared objective agreement would be far above chance. The two recorded GPT traces therefore do not behave like two samples of one objective.
- Simulated traces form clusters: {sim0, sim4, sim6}, {sim1, sim2}; sim3 and sim5 are isolated. They do **not** share one objective.

### 6.2 Single-feature scan (4 features, in the committed script)

Mean within-set rank of the chosen patch (0 = lowest of 20, 1 = highest, chance 0.5, standard error ≈ 0.035) and top-1 accuracy of the argmax / argmin rule:

| Trace | mean | std | Laplacian variance | histogram entropy |
|---|---|---|---|---|
| gpt0 | 0.51 · 0 % / 0 % | 0.61 · 4 % / 1 % | **0.71 · 19 % / 1 %** | 0.67 · 17 % / 0 % |
| gpt1 | 0.56 · 6 % / 6 % | 0.31 · 0 % / 13 % | **0.29 · 1 % / 17 %** | 0.28 · 0 % / 14 % |
| sim0 | **1.00 · 99 % / 0 %** | 0.40 | 0.59 | 0.48 |
| sim1 | **0.00 · 0 % / 99 %** | 0.16 | 0.09 | 0.05 |
| sim2 | 0.36 | **0.01 · 0 % / 81 %** | 0.10 | 0.02 · 0 % / 74 % |
| sim3 | 0.46 | 0.72 · 19 % / 0 % | 0.53 | 0.69 |
| sim4 | 0.83 · 31 % / 0 % | 0.45 | 0.69 | 0.54 |
| sim5 | 0.57 | 0.52 | 0.64 | 0.56 |
| sim6 | 0.74 · 20 % / 6 % | 0.30 | 0.68 | 0.37 |

Reading:

- `sim0` ≈ argmax of mean intensity, `sim1` ≈ argmin of mean intensity (69/70 each). The single miss in each is the *second*-ranked candidate with a margin of ~0.0006, so the true rule is probably a close relative of the plain mean, or carries tiny noise. Not yet resolved.
- `sim2` ≈ minimum contrast (std 57/70), but not exactly std.
- `sim3`, `sim4`, `sim5`, `sim6` are **not** explained by any single one of these features; `sim5` shows no clear signal at all.
- `gpt0` leans towards high local structure, `gpt1` towards low structure — **opposite directions** — and neither is close to deterministic in any single feature (best ≈ 17–19 %).
- The starter notebook's mean-intensity rule scores 1 % on `sim3`; with p = 0.05, P(≤ 1 of 100) ≈ 3.7 %. Below-chance accuracy is itself weak evidence of *avoidance*, which is why the scan always reports both tails.

### 6.3 Session-scratch diagnostics (not in the committed script; to be re-derived by the pipeline)

Run once on DEV with ad-hoc code; listed so the reviewer knows what shaped the hypotheses.

- A wider scan (≈ 30 features incl. other AFM channels and position) ranked "std of the Phase2 channel inside the patch" highest for `gpt0` (mean rank 0.81) even though phase was not shown — phase flips at domain walls, so this is read as a proxy for "the patch contains a wall", not as evidence that GPT saw phase.
- Visual inspection of six DEV decisions per GPT trace: `gpt0`'s choices show a thin dark curved line on an otherwise smooth background; `gpt1`'s choices are featureless uniform patches. Striped patches were common among the rejected candidates of both.
- A 10-feature L2 conditional logit, 10×5-fold CV inside DEV: `gpt0` ≈ 21 % top-1 (mean rank 0.78, log-likelihood −2.61 vs −3.00 uniform), `gpt1` ≈ 23 % (0.76, −2.53); `sim2` ≈ 87 %, `sim4`/`sim6` ≈ 42 %, `sim3` ≈ 21 %, `sim5` ≈ 25 %. Feasibility signal only; features were not designed.
- Drift: for `gpt0` and `gpt1`, the rank of the chosen patch on the main features is similar in DEV steps 0–34 and 35–69 (differences ≤ 0.07). No visible drift.
- Candidate index: no significant deviation from uniform for either GPT trace (χ² p = 0.68, 0.12). Both choose from the second half of the list more often (41/70, 44/70) — not significant, worth a nuisance term.
- Chosen patches are closer to previously chosen locations than random candidates would be (rank of distance-to-nearest-visited 0.25 for `gpt0`, 0.36 for `gpt1`) — **but the deterministic `sim0` shows the same effect more strongly (0.09)**, because preferred image content is spatially clustered. This statistic cannot be read as memory or revisiting without controlling for patch features.

## 7. Leakage map

| Variable | Available before the decision? | Use as predictor |
|---|---|---|
| `patches` (20 candidates) | yes | yes |
| Candidate index 0–19 | yes | yes, as a nuisance/bias term only |
| Recovered `(x, y)` of **each** candidate | yes (derived from patch + image) | yes, with the memorisation caveat of §5 |
| Other AFM channels at candidate locations | exists before the decision, but **not shown to the agent** as far as known | explanatory covariate only; flagged in every result |
| Selections / positions from **earlier** steps of the same trace | yes | yes, for history hypotheses |
| Another trace's selection on the same step | not available to the agent | **no** for prediction; allowed for descriptive agreement analysis |
| `selected_candidate`, `selected_patch`, `position` of the current step | no | **never** |
| `score` | unknown; constant 1.0 | **never** |
| Statistics fitted on data (scalers, PCA, feature selection) | — | fit on training folds only |

## 8. Is the dataset sufficient for the intended claims?

| Claim | Supportable? |
|---|---|
| "Trace X behaves as if it maximises f" for near-deterministic simulated traces | Yes — 100 decisions are ample |
| A quantitative preference model for each GPT trace, beating chance on held-out steps | Probably — DEV signal is ~4× chance with naive features |
| A precise accuracy figure for a GPT trace | Weak — 30 held-out decisions give a 95 % interval of roughly ±15 points |
| "*The* LLM values …" as one statement across the three GPT traces | Not supported by DEV evidence (§6.1) |
| GPT's noise ceiling / self-consistency | Not estimable — no two traces are known replicates of the same objective |
| Generalisation to other images, samples or materials | No — one image, heavy spatial reuse (§5) |
| The LLM's internal reasoning | No — observational behaviour only, stimulus format unknown |

## 9. Discrepancies and open questions for the organisers

1. **Missing file.** The notebook loads `simulated_decision_trace_7.pkl`; the Drive folder and local data contain 0–6 only. The notebook therefore fails at cell 9 as distributed. Not fabricated, not substituted.
2. **Trace numbering.** Notebook `TRACE_ID` indexes the *file list*, not the simulated trace number: 0–2 = GPT 0–2, 3–9 = simulated 0–6. The saved "Trace 6 → 1.0 %" output is `simulated_decision_trace_3` with the mean-intensity reward; reproduced exactly (1/100, step 1 actual 16 vs predicted 18). The saved cell-13 output (`TRACE_ID = 4`: candidate 6, position (189, 183), score 1.0) matches `simulated_decision_trace_1`.
3. **README link** points to `1.4_Decision-making forensic`; the challenge is 1.3.
4. **Notebook says "DART Mode", file says "PFM Mode"** with `DualACMode: 1` — consistent (DART-PFM), noted only for the write-up.
5. **Are the three GPT traces the same prompt, model and temperature?** DEV evidence says `gpt0` and `gpt1` behave oppositely.
6. **What exactly did GPT see?** One montage or 20 images; upscaling; colormap; per-patch auto-contrast (the notebook's `imshow` autoscales each patch, which would hide absolute brightness); candidate labels; positions; the full image; its own earlier selections.
7. **What is `score`**, and is the constant 1.0 intended?
8. **Are simulated agents deterministic? Do they use anything beyond the patch** (other channels, position, history)?
9. **How is accuracy judged** — self-reported held-out accuracy, or a hidden set? On GPT traces only, or simulated too?

## Revision history

- **2026-12-15, after review round 1.** §0 wording corrected (R1). §5: "uniform i.i.d." softened to "consistent with"; per-split proximity added (R8). `scripts/audit_data.py`: docstring no longer claims to reproduce §6.3; steps re-keyed in ascending numeric order with assertions; pickle-scan caveat added (R10). Re-running the script after these changes reproduces every number in §§1–6.2 unchanged.
- §6.3 is kept as written for the record. Its numbers are superseded by `EXPERIMENT_LOG.md` E-013 … E-015, which use the committed pipeline.

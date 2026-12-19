# Confidence estimates: what the scores can and cannot claim

The challenge asks for "statistical confidence estimates for the proposed structures". This note adds two
pieces and tests each on held-out or simulated data. Both are additions; no existing file is changed.

## In one minute

1. **If the true molecule is in the library, the ranking's lead can be turned into an honest probability.** On 8 held-out
   families: stated 86 %, right 83 %; when it says 90 % or more it is right 89 times in 90.
2. **Nothing we have reliably tells that a molecule is NOT in the library.** Best separation (AUROC, 0.5 = coin flip,
   1.0 = perfect): 0.71 when the unknown is a close analogue of library members, 0.82 when it has a new core.
   The current accept gate (lead over the runner-up) scores 0.66 and 0.65.
3. **So a confidence for an experimental unknown must be quoted with the assumed chance that it is in the library.**
   At a 3-in-4 chance, the highest confidence any test case can get is 85 %.
4. **Counting pixels as independent evidence overstates certainty** (98-99 % stated, 80-84 % right under realistic noise).
5. **On the three labelled experimental control fields the top pick is right once**, where the simulation-calibrated
   curve states 84 % on average. Simulation-calibrated confidence does not yet transfer to experiment (section 4).

![open-set separation](confidence_figures/open_set_auroc.png)

## How to proceed (for teammates and their coding agents)

Nothing existing is changed; everything below is additive and runs on CPU in seconds to minutes.

- **To attach a probability to a benchmark or experimental ranking:** `from scripts/open_set_confidence.py` use
  `fit_stage(calibration_rows)` once, then `p_right(model, margin, pi)`. `pi` is your stated chance that the molecule is in
  the library. Report the number WITH its `pi`, e.g. "86 % if in the library (pi = 1); 64 % at pi = 0.75".
- **For the write-up's "statistical confidence" requirement:** quote section 1's table for the stage you submit, and say
  plainly that unknowns outside the library are not reliably flagged (section 3). That is a finding, not a weakness to hide.
- **Do not present the accept gate as an unknown-molecule detector.** It holds false accepts near 5 % only because it also
  rejects 4 of 5 correct answers (30 of 162 accepted). Section 3 has the numbers.
- **If you change the library, the scores or the stages:** rerun the three commands under "Reproduce"; the tables and
  figures regenerate. A change is an improvement if AUROC (section 3) rises beyond the bracketed interval, or log loss
  (section 1) falls, on the TEST families. Do not tune on test families: thresholds and fits use calibration families only.
- **Most useful next experiment:** add 10 to 20 decoy molecules that are deliberately NOT in the library (simulated with the
  same pipeline) plus any labelled experimental stacks, and rerun section 3 on them. Removing a library member, as done
  here, is the best available stand-in but shares the simulator with the library.
- **What would lift open-set separation:** a score on absolute fit quality in physical units (residual against measured
  noise, as `validation/compare.py` does with `chi2_red`) rather than normalised correlation, which is what "top score"
  is here. Section 2 gives the tool for doing that honestly under correlated noise.
- **Agents:** run `pytest -q tests` first (11 pass). Inputs are `ResolveFusion/fusion_results/predictions.csv` and
  `ResolveFusion/fusion_cache/` from branch `feature/resolvefusion-ai`. Outputs go to `docs/confidence_results/` and
  `docs/confidence_figures/`. Do not edit files under `ResolveFusion/`.

## 1. From a score margin to a probability, when the truth may be missing from the library

`scripts/open_set_confidence.py`, run on `ResolveFusion/fusion_results/predictions.csv`
(branch `feature/resolvefusion-ai`). Fitted on the 5 calibration families only (108 cases per stage);
tested on the 8 held-out test families (162 cases per stage: 81 graphs x 2 stress settings).
`pi` is the prior probability that the true molecule is in the library. Each test case enters once with the
truth present (weight pi) and once with it removed (weight 1 - pi; the top pick is then wrong).
Intervals: 1000 bootstrap resamples of the 81 test graphs.

| Stage | pi | Mean stated confidence % | Actually right % | Stated minus right, 95% interval (points) | Log loss | Log loss of a constant guess | Cases given >= 90% (%) | Of those, right % |
|---|---|---|---|---|---|---|---|---|
| Single | 1.00 | 65 | 69 | -11 to +2 | 0.552 | 0.618 | 15 | 100 |
| Single | 0.75 | 50 | 52 | -7 to +3 | 0.671 | 0.692 | 0 | - |
| Single | 0.50 | 34 | 35 | -4 to +3 | 0.639 | 0.645 | 0 | - |
| Independent | 1.00 | 86 | 83 | -2 to +9 | 0.370 | 0.460 | 56 | 99 |
| Independent | 0.75 | 64 | 62 | -2 to +6 | 0.613 | 0.664 | 0 | - |
| Independent | 0.50 | 43 | 41 | -1 to +4 | 0.644 | 0.678 | 0 | - |
| Shared | 1.00 | 85 | 83 | -3 to +8 | 0.358 | 0.451 | 47 | 100 |
| Shared | 0.75 | 63 | 62 | -3 to +5 | 0.607 | 0.662 | 0 | - |
| Shared | 0.50 | 42 | 42 | -3 to +3 | 0.644 | 0.679 | 0 | - |

![calibration](confidence_figures/calibration_held_out.png)
![prior](confidence_figures/confidence_vs_prior.png)

What this shows:
- **The probability is calibrated on average on families it never saw**, at every prior: the interval for
  "stated minus right" contains zero in all nine rows. Band by band it is rougher (figure): between 75 % and 90 % stated it
  is right 67 % (n = 49), and above 90 % it is right 99 % (n = 90). A two-parameter curve on 108 cases is the limit here.
- **With the truth known to be in the library (pi = 1)**, the selected stage (Independent) can state
  >= 90% for 56% of test cases and is right in 99% of them (89 of 90). The existing accept gate passes 30 of 162.
  The two use the same margin; the gate is simply a stricter cut (it equals about 95% on this scale).
- **If there is even a 1-in-4 chance the truth is absent (pi = 0.75), no case reaches 90%** (the highest is 85 %). With the true
  graph removed, the runner-up still leads by a similar margin: 62 of 162 removed-truth cases keep a margin
  that would read >= 90% under pi = 1. The margin separates right from wrong among library members; it
  barely separates "right" from "not in the library".
- So any confidence quoted for an experimental unknown should be quoted with its prior, for example
  "86% if the molecule is in our 192-graph library; 64% if that is 3-to-1 likely; 43% at even odds".

Limits: synthetic queries from the same simulator as the library (the benchmark's own caveat); families
are few (5 and 8); two-parameter logistic fits; the removed-truth test removes one graph only.

## 2. Comparing two candidates against one image: pixels are not independent

`src/molgenesis/validation/confidence.py` takes two `Match` results from `compare()` and returns the
probability that A rather than B explains the image, using the noise correlations measured from the
residual. `compare()`'s docstring already warns that chi2 differences "overstate how decisive the
difference is"; this measures by how much and corrects most of it.

Toy test (`scripts/confidence_calibration_study.py`, 1000 trials per row, truth A or B at random, all
noise at the same per-pixel sigma):

| Noise | Top pick right % (± s.e.) | Stated, independent pixels % | Stated, correlation-aware % | Log loss, independent | Log loss, aware | Wrong among claims > 99%, independent | Wrong among claims > 99%, aware |
|---|---|---|---|---|---|---|---|
| white | 71 ± 1 | 89 | 88 | 0.96 | 0.89 | 66 of 278 | 56 of 240 |
| smooth | 84 ± 1 | 99 | 86 | 2.72 | 0.37 | 133 of 940 | 4 of 211 |
| lines | 80 ± 1 | 98 | 90 | 2.53 | 0.65 | 148 of 903 | 38 of 401 |
| mismatch | 51 ± 2 | 83 | 77 | 1.31 | 0.98 | 46 of 120 | 2 of 9 |

![image pair](confidence_figures/image_pair_calibration.png)

What this shows:
- With correlated noise (smoothing, scan-line offsets) the independent-pixel figure claims 98-99% while the
  pick is right 80-84% of the time. The correlation-aware figure cuts log loss by a factor of 4 to 7.
- **It is still overconfident** (white: 88% stated, 71% right; lines: 90% against 80%). The remaining gap is
  not noise correlation: `compare()` searches rotation and shift separately for each candidate, so each
  candidate gets its own chances to fit noise, and when the model image does not match the data exactly
  (row "mismatch": cubic instead of linear interpolation) both figures are far too sure. Treat the output as
  an upper bound on confidence until it is checked on labelled experimental pairs.
- Tried and dropped: replaying the whole search on surrogate noise (parametric bootstrap). 200 trials per
  noise kind, 60 times the cost, no gain in log loss (0.59 against 0.55; 0.90 against 0.88).

## 3. Open-set benchmark: is the molecule in the library at all?

`scripts/open_set_benchmark.py` reuses the ResolveFusion benchmark's cached features, splits and stage scores unchanged.
Each of the 162 test cases is scored with the truth present, with the true graph removed (close analogues stay), and with
the whole true family removed (a new core). A rejection score should be high for "present and top pick right" and low for
"absent". AUROC is the chance that a random present-and-right case outscores a random absent case. Intervals: 2000
bootstrap resamples of the 81 test graphs. The accept threshold is the 95th percentile of the calibration families'
absent-case scores (so 5 % false accepts on calibration), then applied to test families.

| Stage | Unknown | Rejection score | AUROC (95 % interval) | Test false accepts % | Test cases accepted (of 162) | Of those, right |
|---|---|---|---|---|---|---|
| Single | graph removed | lead | 0.62 (0.55-0.70) | 6 | 27 | 26 |
| Single | graph removed | top | 0.65 (0.61-0.69) | 4 | 12 | 10 |
| Single | graph removed | top+lead | 0.69 (0.62-0.75) | 14 | 35 | 35 |
| Single | family removed | lead | 0.62 (0.55-0.69) | 8 | 26 | 25 |
| Single | family removed | top | 0.78 (0.73-0.83) | 1 | 34 | 31 |
| Single | family removed | top+lead | 0.76 (0.72-0.81) | 6 | 34 | 34 |
| Independent | graph removed | lead | 0.66 (0.58-0.74) | 5 | 30 | 30 |
| Independent | graph removed | top | 0.63 (0.60-0.66) | 4 | 14 | 13 |
| Independent | graph removed | top+lead | 0.71 (0.65-0.76) | 9 | 41 | 41 |
| Independent | family removed | lead | 0.65 (0.59-0.71) | 9 | 42 | 42 |
| Independent | family removed | top | 0.78 (0.75-0.82) | 2 | 46 | 41 |
| Independent | family removed | top+lead | 0.82 (0.77-0.86) | 3 | 38 | 38 |

What this shows:
- **The lead over the runner-up, which the accept gate uses, is weak evidence of membership**: 0.66 and 0.65 for the selected stage.
- **The top score itself helps only against new cores** (0.78) and not against close analogues (0.63). A close analogue
  fits almost as well as the true graph, so absolute fit cannot expose it. This was our own guess for a fix; it is half right.
- **Combining the two is the best available**: 0.71 and 0.82, clearly above chance and clearly short of reliable.
- Thresholds set on calibration families do not hold their false-accept rate exactly on test families (3 to 14 %),
  as expected with 5 calibration families.

Limits: the "unknowns" are library members removed, not independent molecules; same simulator on both sides; four
stages only (Single, Independent, Shared, Local), since the learned stages need the training step.

## 4. The experimental fields: what the calibrated number says, and why not to trust it yet

`scripts/experimental_confidence.py` applies section 1's curve (selected stage: Independent) to the lead of the top
candidate in each experimental field of `ResolveFusion/fusion_results/ranks.csv`.

| Field | Top candidate | Lead | Stated % if in library | at 3-in-4 | at even odds | Truth |
|---|---|---|---|---|---|---|
| 00 | pentacene_Me_2 | 0.001 | 81 | 56 | 35 | unknown |
| 01 | terphenyl_COOH | 0.004 | 88 | 64 | 42 | unknown |
| 02 | pentacene_Me_4 | 0.008 | 91 | 69 | 47 | unknown |
| 02b | pentacene_diMe_0-1 | 0.002 | 84 | 60 | 38 | unknown |
| 03 | pentacene_COOH | 0.011 | 92 | 71 | 49 | unknown |
| 04 | perylene_diMe_0-1 | 0.007 | 90 | 68 | 45 | unknown |
| 05 | pentacene_Me_4 | 0.014 | 93 | 72 | 50 | unknown |
| 06 | branched_Et | 0.011 | 92 | 71 | 49 | unknown |
| 07 | perylene_MeOH_0-1 | 0.018 | 94 | 74 | 52 | unknown |
| 08 | alkyl_OH | 0.015 | 93 | 73 | 51 | unknown |
| 09 | terphenyl_OH_1 | 0.000 | 36 | 18 | 9 | unknown |
| 10 | tetracene_COOH | 0.008 | 91 | 69 | 46 | unknown |
| 11 | fluorene_biphenyl_Me | 0.006 | 89 | 67 | 44 | unknown |
| H2Pc | branched_OH | 0.000 | 71 | 46 | 27 | H2Pc_ref, ranked 9 |
| PTCDA | PTCDA_ref | 0.066 | 97 | 80 | 60 | PTCDA_ref, ranked 1 |
| repeat | terphenyl_NH2_1 | 0.002 | 83 | 59 | 37 | H2Pc_ref, ranked 2 |

What this shows:
- **On the three labelled control fields the top pick is right once** (PTCDA, ranked 1). H2Pc is ranked 9 and 2 in its two
  fields, where the curve states 71 % and 83 %. Mean stated 84 %, right 1 of 3. Three fields from two molecules is a tiny
  sample, but it points one way: **confidence calibrated on simulated queries does not transfer to the experiment.**
- The leads themselves show the shift: the median lead over the 13 unknown fields is 0.008, against an accept
  threshold of 0.028 set on simulation. None of the 13 unknown fields passes the existing gate; only the PTCDA control does.
- **A specific cause for the H2Pc failure, found by looking.** The library geometry of H2Pc (`catalog.json`, UFF) is buckled:
  its heavy atoms span 1.52 A out of plane, where PTCDA and pentacene span 0.00. The simulated H2Pc image has two
  lobes; the measured one has four. This is consistent with a wrong candidate geometry, not a wrong ranking method.
  **Tested later the same day (section 11): with a flat model the control is ranked first on both H2Pc sets.**
- So for the write-up: no unknown field has a structure assignment we can put a defensible number on. What can be said is
  the ranking, the core family that leads, and that the measured confidence on labelled experimental controls is 1 of 3.
- What would change this: more labelled experimental stacks (even 10 would let the curve be refitted on experiment), and a
  fit score in physical units (section 2) so that "fits within noise" can be told from "best of a poor set".

## 5. The benchmark, quantified: difficulty bands and six splits

`scripts/split_benchmark.py` reads the cached features for all 192 library molecules at both noise settings
(384 simulated image stacks) and reports every number with n and a 95 % interval (2000 resamples of molecules).

![Accuracy by difficulty band](confidence_figures/difficulty_bands.png)

**Overall: the top pick is the right molecule in 86 % of stacks (82-90, n = 384).** Where it is hard:

| Band | n stacks | Top pick right | 95 % interval |
|---|---|---|---|
| Side group NH2 | 58 | 74 % | 61-86 |
| Contains nitrogen | 70 | 77 % | 66-88 |
| 22 or more heavy atoms | 78 | 81 % | 70-90 |
| Side group flat in the plane (< 0.3 A) | 274 | 83 % | 78-88 |
| Side group 0.3-1.0 A out of plane | 60 | 97 % | 91-100 |
| Strong noise / mild noise | 192 / 192 | 84 % / 88 % | 79-89 / 83-93 |

Two things here go against what we expected, and we say so:
- **Our a-priori difficulty index does not predict errors** (AUROC 0.53, interval 0.43-0.63; 0.5 means it says nothing).
  It combined out-of-plane height, number of same-core siblings and how small the side group is. The honest reading is
  that we do not yet know how to say in advance which molecules are hard; the bands above are what the data shows.
- **In simulation, groups that stick out of the plane are easier, not harder** (97 % and 88 % against 83 % for flat
  ones): a raised atom gives the probe a strong, distinctive signal. The problem statement says such groups are the hard
  part in experiment. Both can be true: the simulation knows the exact geometry, while a real group can tilt, rotate
  and be pushed by the tip. That gap between simulated and real is the thing to measure next, not a detail.

![Six splits](confidence_figures/split_comparison.png)

**Six ways to split the molecules** (4-fold rotation, every molecule tested once). The trained pairwise ranker:

| Split (what is held out) | Train | Test | Drop against random-stack |
|---|---|---|---|
| random-stack (leaky: one molecule on both sides) | 80 % | 79 % (75-84) | reference |
| random-molecule | 78 % | 78 % (73-83) | 1.4 points (0.5 to 2.3) |
| core family (the team's design) | 81 % | 79 % (75-84) | -0.1 (-1.1 to 1.0) |
| difficulty quartile | 79 % | 77 % (72-82) | 2.3 (0.7 to 4.1) |
| element class | 75 % | 77 % (72-82) | 2.3 (0.4 to 4.2) |
| image cluster (test images look unlike training) | 84 % | 78 % (74-83) | 1.0 (-1.1 to 3.1) |

What this says:
- **Very little of the score is memorisation: at most about 2 points.** The reason is the method's shape: it compares
  an image with a simulated template of each candidate, and the trained part has only 17 weights. There is little
  capacity to memorise molecules. This is a property worth stating to judges; it would not hold for a deep network.
- **The trained ranker (77-79 %) is below the untrained stage (86 %) under every split.** The team's selection rule
  already picks the untrained Independent stage; this confirms that choice on all 192 molecules.
- **The average hides the weak parts.** Holding out all nitrogen-containing molecules, the trained ranker gets 63 %;
  holding out the largest image cluster, 63 %; holding out C,H-only molecules, 90 %.
- **Calibration survives every split on average** (stated minus observed within about 3 points), but not in every
  part: with C,H-only molecules held out the confidence is 82 % stated against 89 % right.

![Reliability and risk-coverage](confidence_figures/reliability_risk_coverage.png)

**Does a stated 80 % come true 80 % of the time?** With whole core families held out: stated 80-90 % (mean 86 %) is
right 80 % of the time (71-88, n = 76); stated 90 % or more is right 98 % (95-100, n = 221); the 70-80 % band is the
weak one (stated 75 %, right 61 %, 44-77, n = 36).

**Answering only when sure.** Answering the most confident half of the stacks gives 2 % error (0-4); three quarters,
6 % (3-10); everything, 14 % (10-18).

All of this is on simulated images. Section 4 is the only check against experiment, and it fails (1 of 3).

## 6. The question turned around: what can we exclude, and do the measured images belong to the benchmark at all?

`scripts/candidate_sets.py` (two seconds from the cached scores).

![Measured against simulated, and side-group confusion](confidence_figures/measured_vs_simulated_and_confusion.png)

**The measured images are outside the benchmark.** The best match score of the top candidate has a median of 0.90
over the 384 simulated stacks and never falls below 0.73. For the 13 unknown measured fields the median is 0.61.
**12 of the 13 unknown fields score below every one of the 384 simulated in-library stacks**, and 5 score below every
simulated stack even with the whole true family removed from the library. The correctly identified control (PTCDA,
0.77) sits at the 1st percentile of the simulated distribution. So the benchmark's noise and distortion settings do
not reach what the microscope does to an image, and any number calibrated on them (sections 1, 3, 5) describes a
regime the measurements are not in. This is the quantitative form of the simulation-to-experiment gap, and it is the
single most important number for anyone reading the 86 %.

**Candidate sets with guaranteed coverage (split conformal prediction).** Keep every candidate whose score is within
q of the top; choose q on calibration molecules so the true molecule would have been kept 90 % of the time; test on
held-out core families.

| Target coverage | Coverage on held-out families | Mean set size | Sets of size one |
|---|---|---|---|
| 90 % | 90.9 % (88.0-93.8) | 1.1 | 86 % |
| 95 % | 95.8 % (93.8-97.7) | 1.4 | 67 % |
| 98 % | 98.4 % (97.1-99.5) | 1.9 | 51 % |
| 99 % | 98.4 % (97.1-99.5) | 1.9 | 49 % |

- On simulation the guarantee holds as designed, and the sets are small: about two candidates buys 98 %.
- 99 % of sets stay inside one core family: **in simulation the core is never in doubt; the side group is.**
- The guarantee is an average. Nitrogen-containing molecules are covered 84 % of the time at the 90 % target
  (75-92), NH2 83 %, unsubstituted molecules 83 %.
- **A set cannot say the answer is missing.** With the true molecule removed, 89 % of sets are still a single
  candidate: a confident wrong identification. Coverage is a statement about candidates in the library only.
- **On the measured controls the sets fail:** at the 99 % setting the known molecule is inside the set for PTCDA and
  outside it for both H2Pc sets. Coverage 1 of 3 where 99 % was promised, for the reason in the first paragraph (and
  the buckled H2Pc model, section 4).

**Which side groups get confused (simulation).** When the top pick is wrong, it has the right core 93 % of the time.
The closest pairs: hydrogen against hydroxyl (rival wins 6 % of comparisons), hydroxyl at two positions, hydrogen
against amine, amine against hydroxyl (8 %). Methyl, ethyl and carboxyl are rarely confused with anything. These are
the flat, small, electron-rich groups, where a model built from spherical atoms has least to go on.
**The confusions are a property of the molecule pair, not of the noise:** in all 31 cases where the strong-noise
stack was misidentified, the wrong pick was among the five nearest rivals on the independent mild-noise stack
(2.6 % expected by chance). So the list of pairs that cannot be told apart can be published before any measurement.

## 7. One row per measured field: what is decided, what is not

`scripts/half_scan_test.py` adds a check that needs no labels and no simulation-calibrated threshold: rank each field
twice, from two disjoint halves of its scans, and see whether the same molecule wins. (Cryo-electron microscopy does
the same with two half-maps and trusts only what both show.) It uses the per-scan scores of the Physics stage, the
only stage saved per scan; its winners on fields 02, 03 and 05 equal the Independent stage's.

| Field | Scans | Top candidate | Match score | Same winner from random half-stacks | Odd vs even scans | Candidates not excluded (99 % set, simulation-calibrated) | Reading |
|---|---|---|---|---|---|---|---|
| 00 | 4 | pentacene_Me_2 | 0.6 | 0 % | same core | 7 | core only |
| 01 | 7 | terphenyl_COOH | 0.67 | 0 % | differ | 7 | unassigned |
| 02 | 10 | pentacene_Me_4 | 0.74 | 84 % | same | 3 | candidate, reproducible |
| 02b | 5 | pentacene_diMe_0-1 | 0.58 | 0 % | differ | 8 | unassigned |
| 03 | 5 | pentacene_COOH | 0.56 | 80 % | same | 1 | candidate, reproducible |
| 04 | 6 | perylene_diMe_0-1 | 0.57 | 0 % | differ | 2 | unassigned |
| 05 | 6 | pentacene_Me_4 | 0.66 | 32 % | same | 1 | candidate, weakly reproducible |
| 06 | 6 | branched_Et | 0.61 | 28 % | differ | 1 | unassigned |
| 07 | 6 | perylene_MeOH_0-1 | 0.73 | 0 % | same core | 1 | core only |
| 08 | 1 | alkyl_OH | 0.61 | n/a | n/a | 1 | too few scans to test |
| 09 | 5 | terphenyl_OH_1 | 0.65 | 0 % | same core | 17 | core only |
| 10 | 2 | tetracene_COOH | 0.66 | n/a | n/a | 2 | too few scans to test |
| 11 | 5 | fluorene_biphenyl_Me | 0.59 | 8 % | differ | 6 | unassigned |
| H2Pc | 6 | branched_OH | 0.48 | 0 % | differ | 8 | control: WRONG (true molecule ranked 9) |
| PTCDA | 1 | PTCDA_ref | 0.77 | n/a | n/a | 1 | control: right |
| repeat | 14 | terphenyl_NH2_1 | 0.53 | 19 % | same | 4 | control: WRONG (true molecule ranked 2) |

- **Of the 11 unknown fields with four or more scans, odd and even scans name the same molecule in 3 (02, 03, 05)** and
  the same core in 6. Over 500 random halvings the winner repeats in 84 % (02), 80 % (03) and 32 % (05).
- **On the H2Pc control the halves disagree**, which is the right behaviour: the check flags the one field we know is wrong.
  On the H2Pc repeat series the halves agree on a wrong molecule, so **reproducible is not the same as correct**: both
  halves share the tip, the simulator and the library (and the buckled H2Pc model, section 4).
- **Superseded in part by section 12:** with the library flattened, field 03 no longer repeats and field 07 becomes
  the best lead. Read the two sections together.
- What we would write for the unknowns: fields 02 and 03 have a reproducible best candidate (pentacene with a methyl
  group; pentacene with a carboxylic acid group) **within this library**; their match scores (0.74, 0.56) are below
  every simulated in-library case (section 6), so these are candidates to test, not identifications. Field 05 is weaker.
  The other fields are unassigned.
- **Pentacene is probably a stand-in** (`scripts/standin_bias.py`). It is the top family in 5 of the 13 unknown fields
  (00, 02, 02b, 03, 05) while holding 14 of 192 library entries (7 %; chance of 5 or more by that share, treating fields as independent, which 02 and 02b may not be: about
  0.2 %). It also has the highest mean score of any family across all 13 unknown fields and 21 of their 65 top-5
  places. In simulation, with the true family removed, pentacene wins only 14 of 356 times, and all 14 are
  tetracene stacks: when a linear acene is missing, its nearest linear sibling takes over. So the repeat on
  fields 02, 03 and 05 fits "an elongated aromatic molecule that is not in the library, with pentacene as the
  nearest thing" at least as well as "pentacene". A 2026 study of asteroid Ryugu by the same kind of microscopy
  reports mostly large polycyclic aromatics (abstract only; DOI 10.1038/s41467-026-71484-y). Test: add longer and
  kinked acenes (hexacene, picene, pentaphene, dibenzo-anthracenes) to the library and see whether pentacene keeps
  the lead.
- What would settle 02 and 03: a scan height or tip chosen to separate the top candidate from its nearest rivals, and
  a check of whether pentacene derivatives are plausible in this sample at all (section on literature, branch
  `amit/valency-bond`: pentacene has no co-mention with meteorites in the abstracts searched).

## 8. Tried and did not help: a scale-free lead

`scripts/shift_robust_lead.py`. Idea: divide the lead by the spread of the field's own scores, so that a calibration
learned at one noise level transfers to another. Calibrated on mild-noise stacks and tested on strong-noise stacks of
other core families (n = 192):

| Lead | Stated | Observed | Gap (95 % interval) | AUROC right vs wrong |
|---|---|---|---|---|
| raw (top minus second) | 86 % | 84 % | +2.1 (-2.6 to +7.0) | 0.85 (0.80-0.91) |
| divided by the standard deviation of the 192 scores | 87 % | 84 % | +3.6 (-1.2 to +8.4) | 0.85 (0.79-0.90) |
| divided by (top minus 20th score) | 87 % | 84 % | +3.4 (-1.4 to +8.8) | 0.80 (0.74-0.87) |

- **No gain.** The raw lead already transfers between the two simulated noise levels within the interval, and the
  normalised versions are no better (the third is worse at ranking right above wrong).
- **The simulated noise shift is too small to be a stand-in for reality.** All three versions give the two wrongly
  identified H2Pc controls 64-88 % and the unknown fields 78-96 % (field 09 excepted). A calibration that survives
  mild-to-strong noise says nothing about surviving the step to the microscope (section 6).
- Kept as a negative result so nobody repeats it.

## 9. What makes a case hard: look-alikes in the library, not the molecule

`scripts/lookalike_difficulty.py` (about five minutes: it correlates all 192 x 192 noise-free library images over 36
rotations). For each molecule, the look-alike similarity is the best image correlation with any other library molecule.
It is known before any test is run.

![Accuracy by look-alike quartile](confidence_figures/lookalike_bands.png)
![Library size and look-alike removal](confidence_figures/lookalike_library_size.png)

| Predictor of an error (known beforehand) | AUROC (95 % interval) |
|---|---|
| **similarity to the nearest look-alike in the library** | **0.84 (0.79-0.89)** |
| number of close look-alikes | 0.77 (0.71-0.83) |
| heavy atoms | 0.56 (0.47-0.65) |
| noise setting | 0.54 (0.48-0.61) |
| difficulty index from the molecule alone (section 5) | 0.53 (0.42-0.63) |
| side group height out of plane | 0.43 (0.34-0.52) |

- **Top pick right: 100 % for the most distinct quarter of molecules (n = 96), 98 %, 85 %, and 61 % (50-72) for the
  most confusable quarter.** The index in section 5 failed because difficulty is not a property of a molecule.
- Of 54 errors, 37 pick the single nearest look-alike and 50 a molecule with the same core. Remove only each
  stack's nearest look-alike: 86 % becomes 95 % (92-97). Remove all same-core siblings: 99 %.
- **Top-1 accuracy is a function of library size:** 99.6 % with 5 random candidates (truth included), 98 % with 20,
  92 % with 100, 86 % with 192. A retrieval accuracy quoted without the library size and its look-alike structure
  cannot be compared with anything.
- Limit: the similarity uses the same simulator and the same correlation the matcher uses, so it is a lower bound
  on real confusion.

**Near and far unknowns** (`scripts/near_far_unknowns.py`): remove the true molecule and ask whether the scores
notice, separately for molecules with and without a close look-alike left in the library. All 384 stacks.

| Removed molecule's nearest look-alike | AUROC, lead | AUROC, top score | Lead still above the usual median |
|---|---|---|---|
| far (most distinct quarter) | 0.54 (0.47-0.61) | **0.80 (0.75-0.84)** | 42 % |
| second quarter | 0.54 (0.47-0.61) | 0.60 (0.56-0.64) | 40 % |
| third quarter | 0.57 (0.48-0.66) | 0.56 (0.52-0.60) | 34 % |
| near (closest look-alike quarter) | 0.57 (0.50-0.63) | 0.52 (0.48-0.55) | 40 % |

- **The lead is blind to a missing answer whether the unknown is near or far** (the accept gate uses the lead).
- **The top score sees far unknowns (0.80) and is blind to near ones (0.52).** So "not in the library" is detectable
  only for molecules unlike anything in it, and a missing side-group variant is invisible. This is the "near-known
  unknown" failure named in the open-set literature (see `docs/literature` on branch `amit/valency-bond`).
- (Section 2 reports 0.66 for the lead on the 162 test-family stacks using the stage's own margin; this table uses
  all 384 stacks and the raw lead of the Independent score. Both say the same thing: close to a coin flip.)

## 10. One probability per question: core, side group, position

`scripts/posterior_confidence.py`. Turn a stack's 192 scores into probabilities with one fitted number (a
temperature, fitted with one core family left out at a time), then add up the probabilities of all candidates that
share a core, or a core and a side-group type.

| Question | n | Right (95 % interval) | Mean stated | Calibration error |
|---|---|---|---|---|
| core | 384 | 98.7 % (97.4-99.7) | 98.1 % | 1.2 |
| side-group type, given the core | 379 | 86.8 % (82.7-90.6) | 85.2 % | 4.0 |
| position, given core and group | 181 | 100 % | 99.4 % | 0.6 |
| exact structure | 384 | 85.9 % (81.8-89.8) | 83.4 % | 3.3 |

- **In simulation the core is essentially decided (99 %) and all the uncertainty is the side-group type.** Report
  them separately: "pentacene core, 98 %; methyl against hydroxyl, 60 to 40" says more than "pentacene_Me, 59 %".
- All 54 errors keep either the core (50) or nothing; none keeps the core and group and misses only the position.
- The same script screens library geometries: **62 of 192 library models have a core spanning more than 0.3 angstrom
  out of plane, 42 more than 1 angstrom** (H2Pc 1.52; the biphenyl, terphenyl, bifluorenyl, alkyl and branched
  families). Some of these twist in the gas phase and flatten on a metal surface; the H2Pc failure (section 4) may
  therefore not be the only one of its kind.
- Sections 9 and 10 were first computed by helper sessions on 17 Dec and re-run here with identical numbers.

## 11. The H2Pc test, run: flatten the model and the control is identified

Section 4 proposed that H2Pc fails because its library model is bent by 1.5 angstrom. Tested on 17 Dec
(`scripts/h2pc_flat_simulate.py`, `scripts/h2pc_flat_rescore.py`; results and the two flat models in
`docs/confidence_results/h2pc_flat/`).

![Bent against flat H2Pc](confidence_figures/h2pc_flat_test.png)

- **Reproduction first.** Re-simulating the library's own H2Pc and PTCDA geometries with the settings in
  `ResolveFusion/expand.py` (ppafm 0.4.1) returns arrays identical to the committed library entries (largest
  difference 0.0). Re-ranking the measured fields from an untouched copy of `ResolveFusion` reproduces the
  committed ranks (H2Pc 9th and 2nd, PTCDA 1st).
- **Two flat models, made independently:** (a) every atom of the library model projected onto its mean plane;
  (b) the same molecule relaxed with a second force field (MMFF94), which leaves it flat to 0.001 angstrom.
- **Result, same for both:**

| Measured set | Library model (bent) | Flat model (projected) | Flat model (MMFF94) |
|---|---|---|---|
| H2Pc, 6 scans | rank 9, score 0.464 | **rank 1**, score 0.633, lead 0.158 | **rank 1**, score 0.642, lead 0.167 |
| H2Pc repeats, 14 scans | rank 2, score 0.533 | **rank 1**, score 0.711, lead 0.176 | **rank 1**, score 0.711, lead 0.176 |
| PTCDA, 1 scan | rank 1 | rank 1 (unchanged) | rank 1 (unchanged) |

- **The measured controls are now right 3 of 3** (two molecules, three image sets), up from 1 of 3. The flat model
  is also more specific: on the 13 unknown fields it falls from a middling rank to between 79th and 192nd, and no
  unknown field's top candidate changes.
- **What a correct identification looks like on real images.** With a correct model, the known molecule leads
  the best candidate of any other core family by 0.066 (PTCDA), 0.167 and 0.176 (H2Pc). Among the 13 unknown fields
  the largest such lead is 0.032 (field 07), then 0.022 (field 02); most are below 0.015. **No unknown field shows
  even half the lead of the weakest correct control.** So for every unknown, either the molecule is not in the
  library or its library model has the wrong shape. Section 10 counted 42 library models bent by more than
  1 angstrom, so the second reading is live.
- **Caveats.** Three control sets from two molecules. The flat model was chosen after seeing the failure, though
  a flat phthalocyanine on a metal surface is the expected geometry and both flattening routes agree. PTCDA and
  H2Pc have no close look-alike in the library; an unknown with same-core siblings would show a small lead over
  its siblings even if right, which is why the comparison above is made between core families.
- **Proposed change for the team (not made here; this branch does not edit `ResolveFusion/`):** replace
  `library/H2Pc_ref.npy` and the H2Pc coordinates in `catalog.json` with the MMFF94 version in
  `docs/confidence_results/h2pc_flat/`, then rebuild the cache. And screen every library model for planarity
  before simulating: for a molecule adsorbed flat on a metal, a gas-phase force-field geometry that buckles the
  aromatic core is the wrong input. `julius/structural-relaxation` describes the surface relaxation that does
  this properly.

## 12. The whole library flattened: controls hold, and most unknown assignments move

Section 10 counted 62 library models whose aromatic core is not flat. `scripts/flat_library_simulate.py` rebuilt the
other 61 the way section 11 rebuilt H2Pc: core heavy atoms held at z = 0, side groups and hydrogens relaxed (MMFF94),
re-simulated with the team's settings (one cluster job, 8 cores, 23 seconds, no failures).
`scripts/flat_library_rescore.py` then re-ranked every measured field in a copy of `ResolveFusion`. Results:
`docs/confidence_results/flat_library/` (the 61 models are in the archive there).

| Field | Scans | Top, original library | Top, flat library | Score | Lead over the best other core family | Same winner from half-stacks | Same core from half-stacks | Reading |
|---|---|---|---|---|---|---|---|---|
| 07 | 6 | perylene_MeOH_0-1 | perylene_MeOH_0-1 | 0.73 | 0.052 | 69 % | 69 % | BEST LEAD: stable to the library change, repeats on half the scans, score near the PTCDA control. A perylene core with two small groups (methyl and hydroxyl) side by side. Not an identification: lead is below the control range |
| 02 | 10 | pentacene_Me_4 | pentacene_diMe_0-1 | 0.73 | 0.014 | 46 % | 88 % | core-level lead: pentacene core repeats (88 %); side group undecided; pentacene may be a stand-in |
| 08 | 1 | alkyl_OH | alkyl_NH2 | 0.6 | 0.098 | n/a | n/a | single scan: alkyl-benzene family leads by a control-sized margin, but repeatability cannot be tested and the score is low |
| 05 | 6 | pentacene_Me_4 | bifluorenyl_model_H | 0.67 | 0.013 | 40 % | 40 % | weak: top candidate changed with the library; repeats 40 % |
| 10 | 2 | tetracene_COOH | tetracene_COOH | 0.66 | 0.008 | n/a | n/a | two scans: top unchanged, lead small |
| 03 | 5 | pentacene_COOH | pentacene_COOH | 0.56 | 0.003 | 0 % | 0 % | not robust: repeated with the old library and Physics stage, does not with the flat library |
| 00 | 4 | pentacene_Me_2 | fluorene_biphenyl_Me | 0.63 | 0.011 | 0 % | 34 % | unassigned: top candidate not stable |
| 01 | 7 | terphenyl_COOH | pentacene_Me_4 | 0.64 | 0.008 | 4 % | 21 % | unassigned: top candidate not stable |
| 02b | 5 | pentacene_diMe_0-1 | terphenyl_Et | 0.6 | 0.007 | 0 % | 14 % | unassigned: top candidate not stable |
| 04 | 6 | perylene_diMe_0-1 | branched_COOH | 0.57 | 0.011 | 0 % | 0 % | unassigned: top candidate not stable |
| 06 | 6 | branched_Et | branched_NH2 | 0.51 | 0.005 | 0 % | 10 % | unassigned: top candidate not stable |
| 09 | 5 | terphenyl_OH_1 | tetracene_diMe_0-1 | 0.65 | 0.006 | 13 % | 13 % | unassigned: top candidate not stable |
| 11 | 5 | fluorene_biphenyl_Me | bifluorenyl_model_Me | 0.58 | 0.002 | 19 % | 25 % | unassigned: top candidate not stable |
| PTCDA | 1 | PTCDA_ref | PTCDA_ref | 0.77 | 0.084 | n/a | n/a | control: right |
| H2Pc | 6 | branched_OH | H2Pc_ref | 0.64 | 0.139 | 88 % | 88 % | control: RIGHT with the flat model |
| repeat | 14 | terphenyl_NH2_1 | H2Pc_ref | 0.71 | 0.128 | 100 % | 100 % | control: RIGHT with the flat model |

- **The controls hold: 3 of 3**, and the two H2Pc sets repeat on half-stacks (88 % and 100 %). Their lead over the best
  other core family is 0.084 (PTCDA), 0.139 and 0.128 (H2Pc).
- **The top candidate changes in 10 of the 13 unknown fields, and the top core family in 7.** The earlier
  assignments were not robust to the shape of library models that the unknowns were never matched to correctly in
  the first place. This is the largest robustness effect measured in this document, larger than any split.
- **Why so much moves.** A bent model is a blurry, lumpy template that matches many images moderately well (the bent
  H2Pc ranked in the middle for most fields; flat, it ranks last for most and first for its own). Flattening
  removes these generic competitors.
- **(Refined by section 13: the perylene core of field 07 holds up; its side groups do not.)**
- **Field 07 is the best lead.** Its top candidate (`perylene_MeOH_0-1`: a perylene core with a methyl and a hydroxyl group on neighbouring ring positions, C21H14O) is
  unchanged by the library change, wins from both odd and even scans and in 69 % of random half-stacks, scores 0.73
  (PTCDA control: 0.77), and leads the best other core family by 0.052 and the next candidate of its own family
  by 0.044. The control range for the family lead is 0.084 to 0.139, so this is short of an identification. What
  can be said: field 07 is consistent with a perylene-like five-ring core carrying two small neighbouring groups.
- **Field 02 keeps its pentacene core** (88 % of half-stacks) but not its side group (methyl became dimethyl;
  lead 0.002). Section 7's stand-in caveat applies.
- **Field 03 does not hold up.** Section 7 reported it as reproducible (old library, Physics stage: 80 %). With the
  flat library and the Independent stage its halves never agree. It is withdrawn as a lead.
- **Field 08** (one scan) now has an alkyl-benzene family lead of 0.098, inside the control range, because its
  bent competitors were removed. One scan cannot be split, and the score is 0.60, so it is a pointer for the next
  measurement, not a result.
- **Done later (section 14):** the simulated benchmark regenerated with the flat library gives the same accuracy
  (84.9 % against 85.9 %). **Still an assumption:** whether every twisted molecule really lies flat on the surface used is
  an assumption (true for H2Pc on the evidence of section 11; plausible but unchecked for biphenyl-type cores and
  alkyl chains). `julius/structural-relaxation` is the right tool to replace this shortcut.
- **Proposed change for the team:** adopt flat-core models (or surface-relaxed ones) for the 62 entries and rebuild
  the cache before quoting any field assignment.

## 13. Stand-in test: 56 molecules from outside the library, and a noise floor for leads

If a lead is real it should survive when plausible rivals that were never in the library are added.
`scripts/stand_in_simulate.py` built 56 such molecules (flat cores, MMFF94, the team's simulation settings; one
cluster job, 38 seconds) and `scripts/stand_in_rescore.py` re-ranked every measured field against the
flat library plus these (248 candidates), in a copy of `ResolveFusion` (its check that there are exactly 19 cores was
relaxed in the copy). Results and models: `docs/confidence_results/stand_in_test/`.

- **What was added:** 14 other ring systems, bare (benzo[a]pyrene, benzo[e]pyrene, benzo[ghi]perylene, coronene,
  picene, pentaphene, dibenz[a,h]anthracene, benz[a]anthracene, triphenylene, fluoranthene, benzo[k]fluoranthene,
  hexacene, heptacene, anthanthrene); perylene with one hydroxyl, methyl or amine at each distinct position (9); and
  perylene with one methyl and one hydroxyl at 33 distinct pairs of positions.
- **No added molecule takes first place in any of the 16 measured sets.** The three controls keep their leads.
- **A noise floor, from ten accidental twins.** Ten of the added molecules are the same compound as an existing
  library entry, rebuilt with a different force field. Across the 16 measured sets, the two models of the same
  molecule differ in score by a median of 0.006, by more than 0.022 in one case in ten, and by up to 0.096.
  **A lead smaller than about 0.02 is within what the choice of geometry model alone can produce.** The correct
  controls lead by 0.084 to 0.139; 11 of the 13 unknown fields lead by less than 0.02 over the best other core family.
- **Field 07, restated.** The top 14 of 248 candidates are all perylene derivatives, ahead of every other ring system
  including the 14 new ones. So the core-level reading (a perylene-like five-ring core) survives the test. The
  side groups do not: the library's methyl-plus-hydroxyl candidate scores 0.733, but the same molecule rebuilt scores
  0.697, level with a dozen other perylene variants (0.68 to 0.70). And the lead of the perylene family over the best
  other core is 0.052 with the library's model and 0.016 with the rebuilt one. **Field 07: perylene-like core
  supported by rank, not yet by margin; side groups undetermined.**
- **Field 02, restated.** Pentacene 0.734, hexacene 0.729, tetracene 0.720, heptacene 0.708, picene 0.694,
  pentaphene 0.688. The differences between four, five and six rings are at the noise floor. **Field 02: a linear
  acene of about four to six rings; length and side groups undetermined.** Kinked five-ring isomers score lower.
- **What this says about the task.** Out-of-plane and in-plane side groups (the organisers' question) are, on these
  measured images and with these models, below the noise set by model geometry. Getting the candidate geometries
  right (surface-relaxed, as `julius/structural-relaxation` sets out to do) is the step that would lower that
  floor; a better ranker would not.

## 14. The simulated benchmark, regenerated with the flat library

Section 12 left this open. `scripts/flat_library_regenerate_benchmark.py` rebuilt all 384 simulated stacks from
the flat library (68 seconds, three processes, in a copy of `ResolveFusion`), and
`scripts/flat_library_benchmark_accuracy.py` compared first-place accuracy of the Independent stage, stack by stack,
with the original cache. Intervals resample whole molecules.

| Stacks | Molecules (stacks) | Original library | Flat library | Change |
|---|---|---|---|---|
| All | 192 (384) | 85.9 % (82.0-89.6) | 84.9 % (80.7-88.8) | -1.0 points (-3.1 to +1.0) |
| The 62 molecules whose model was flattened | 62 (124) | 92.7 % (87.9-97.6) | 90.3 % (83.9-96.0) | -2.4 points (-8.9 to +3.2) |
| The 130 untouched molecules | 130 (260) | 82.7 % (77.7-87.7) | 82.3 % (76.9-87.3) | -0.4 points (-1.2 to 0.0) |

- **The headline accuracy does not move.** Every number of sections 1 to 10 was computed with the original library;
  this says they would be about the same with the corrected one.
- **And that is the warning.** The same change took the real controls from 1 of 3 to 3 of 3 (section 11) and moved the
  top candidate in 10 of 13 unknown fields (section 12). A simulated benchmark builds its test images from the same
  models it matches against, so it is self-consistent whatever the models look like: **it cannot detect a wrong
  model.** Only images of known molecules from the microscope can. Two such molecules exist in this data set.
- A bent model was, if anything, slightly easier to recognise in simulation (92.7 % against 90.3 %, within noise):
  a twist is a distinctive feature. On the surface the feature is not there.

## 15. Calibrating the confidence on real scans, with the flat library

Section 13 used the H2Pc flat model in a library that was otherwise the original. `scripts/experiment_calibration_flat_library.py`
repeats it with the whole library flattened (section 12) and the simulated benchmark regenerated (section 14). Results:
`docs/confidence_results/flat_library/calibration/`.

| Temperature taken from | Real scans | Stated | Right | Log loss |
|---|---|---|---|---|
| Simulated scans (T = 0.0042) | all 21 | 97 % | 67 % | 6.47 |
| The same 21 real scans (in-sample, T = 0.028) | all 21 | 64 % | 67 % | 1.70 |
| Simulated scans | 7 held out | 100 % | 71 % | 2.32 |
| Real scans: 14-scan H2Pc repeat series (T = 0.035) | the other 7 | 57 % | 71 % | 1.18 |

- **The real-scan scale is about 7 times wider than the simulated one** (T ratio 6.7, interval 3.2 to 10.8), against 4.8
  (2.3 to 7.8) with the original library. The direction is the same; the size is not stable, which is one more reason
  to treat the calibration as a working estimate.
- **Scans needed on real H2Pc, flat library:** one scan names H2Pc 68 % of the time, two 92 %, three 95 %, four or more 100 %.
- **Unknown fields, real-scan scale, flat library:** no core reaches more than 43 % (field 02, pentacene; field 10 is
  39 %). With the original library the highest was 53 %. Every structure-level confidence is below 17 %. A 90 % candidate
  list holds 23 to 145 molecules.
- **Held-out caveat, kept:** the honest test scores 57 % stated against 71 % right, so even the held-out scale is
  slightly cautious on these two molecules. Two molecules are not enough to say the scale is right in general.
- **The side-group question stays uncalibrated** on real images: both controls are single members of their core family
  (section 13).

## Reproduce

    pytest -q tests                      # 11 tests, 5 of them new
    python scripts/open_set_confidence.py ResolveFusion/fusion_results/predictions.csv docs/confidence_results/open_set_calibration.json
    python scripts/open_set_benchmark.py ResolveFusion docs/confidence_results
    python scripts/confidence_calibration_study.py docs/confidence_results/image_pair_calibration.json 1000
    python scripts/experimental_confidence.py ResolveFusion/fusion_results docs/confidence_results
    python scripts/candidate_sets.py ResolveFusion docs/confidence_results
    python -P scripts/half_scan_test.py ResolveFusion docs/confidence_results
    python -P scripts/lookalike_difficulty.py ResolveFusion docs/confidence_results
    python scripts/near_far_unknowns.py ResolveFusion docs/confidence_results/pair_similarity.npy docs/confidence_results
    python -P scripts/posterior_confidence.py ResolveFusion docs/confidence_results
    python scripts/shift_robust_lead.py ResolveFusion docs/confidence_results
    # section 11 (needs ppafm and rdkit for the first line; work in a COPY of ResolveFusion for the second)
    python scripts/h2pc_flat_simulate.py <dir holding H2Pc_ref.xyz, H2Pc_ref.mol, PTCDA_ref.xyz from ResolveFusion/library>
    python -P scripts/h2pc_flat_rescore.py <copy of ResolveFusion> H2Pc_mmff.npy mmff_coords_centered flat_info.json mmff
    # section 12 (first line needs ppafm and rdkit)
    python scripts/flat_library_simulate.py ResolveFusion <out dir> 0.3
    python -P scripts/flat_library_rescore.py <copy of ResolveFusion> <out dir> H2Pc_mmff.npy flat_info.json rescore_all.json
    # section 13 (first line needs ppafm and rdkit; the copy must already hold the flat library)
    python -P scripts/flat_library_regenerate_benchmark.py <absolute path of a copy of ResolveFusion holding the flat library, numbered cache files removed> 3
    python -P scripts/experiment_calibration_flat_library.py <copy of ResolveFusion with flat library and regenerated cache> <decoy dir> docs/confidence_results/flat_library/calibration docs/confidence_figures
    python -P scripts/flat_library_benchmark_accuracy.py ResolveFusion <that copy> docs/confidence_results/flat_library/flat_all.json out.json
    python scripts/stand_in_simulate.py <decoy dir>
    python -P scripts/stand_in_rescore.py <copy of ResolveFusion> <decoy dir> rescore_decoys.json
    python scripts/candidate_sets_figures.py docs/confidence_results docs/confidence_figures
    python scripts/split_benchmark.py ResolveFusion docs/confidence_results
    python scripts/split_benchmark_figures.py docs/confidence_results docs/confidence_figures
    python scripts/confidence_figures.py ResolveFusion/fusion_results/predictions.csv

`ResolveFusion/` is on branch `feature/resolvefusion-ai`; `validation/compare.py` is on `peter/edge-sites`, which this branch is based on.

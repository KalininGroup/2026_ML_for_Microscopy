# Decisions log

Short notes on what we chose and why, newest at the bottom. Anyone on the
team (or Gemini) should be able to read this and know where we are.

## 2026-12-15: Stage 0, setup and baseline

**What we did**
- Forked `DL4EM/michack3-reliable-sem` so the original authors are credited automatically.
- Used the full HCCI archive we already downloaded (`HCCI Dataset.zip`, published MD5 verified)
  with `python scripts/download_data.py --archive "../HCCI Dataset.zip"`.
  This prepares 12 regions x 4 views (BSE/SE x low/high dwell), centre-cropped to 1024 x 1024.
- Ran both starter baselines:
  `python scripts/run_baseline.py --data data/processed --output results/public --abstain`
  and the same with `--method otsu`.

**Result: our numbers match `docs/baseline-results.md`** (fraction MAE, percentage points)

| Policy | Fitted threshold | Otsu |
|---|---:|---:|
| Training mean | 14.26 | 14.26 |
| Always low | 20.06 | 15.67 |
| Always high | 20.97 | 14.41 |
| Random upgrade (seed 17) | 19.48 | 14.43 |
| Quality gate | 22.35 | 15.09 |
| Quality gate + abstain | 50.90 at 1/12 accepted | 35.33 at 4/12 accepted |

So the setup works, and the starting point is: simply guessing the training average beats
every image-based method in the starter.

**What we saw in the images** (`python scripts/show_views.py`, writes `results/views/`)
- Detail_Nital regions, fitted threshold, always-low:
  AsCast predicted 11.1% vs reference 62.0%; Q980_0h_WC 66.3% vs 41.7%; Q980_9h_AC 23.8% vs 27.8%.
- ~~In the AsCast image the carbide regions look brighter ... in Q980 darker.~~ **Wrong, corrected below (all 12 regions checked): I misread the mask.**
- Some views contain round spots that are dark in BSE and bright in SE. ~~The mask does not
  label them as carbide.~~ **Corrected Dec 16: it depends on the region, see the all-12 alignment check.**

**Decisions**
- Run locally on our laptops; Colab only as a backup.
- Plan order: reproduce (done) -> better measurement -> uncertainty + accept/abstain ->
  (bonus) request another view -> write-up and video on Thursday.
- Simple methods before machine learning; an easier problem done well beats an unfinished ambitious one.

**Data credit**: Bachmann, Stiefel, Müller and Mücklich, HCCI dataset, Zenodo, DOI 10.5281/zenodo.21931379 (CC BY 4.0).

## 2026-12-15: Team split

Three workers, each owning its own files (details were in TEAM.md, removed before submission):
1. Alexander + Claude Code: measurement code and trust rule (`src/`, `scripts/`, `tests/`).
2. Teammate + Claude Code (sponsor API credits): plots, figures, results table, all-regions check (`figures/`, `scripts/plots_*.py`).
3. Teammate + Gemini: physics research, image observations, summary, video script (`notes/`, `report/`).
Why: each tool does what it is best at, API credits go only to coding, and nobody edits the same files.

## 2026-12-15: All 12 regions checked (corrects the Stage 0 note)

`python scripts/show_views.py --rois <all 12 names>` and a per-view brightness check
(mean pixel value inside vs outside the reference mask).

**Carbides are darker than the matrix in BSE in all 12 regions, all 3 specimens, both dwells.**
There is no bright/dark flip between specimens. Raw BSE means (carbide / matrix, 0-255):
AsCast 100-168 / 155-213, Q980_0h_WC 62-108 / 136-145, Q980_9h_AC 105-133 / 153-208.

**Why the fitted threshold still fails across specimens:** the *level* moves, not the direction.
The starter stretches each image (1st-99th percentile to 0-1) and then learns one cut-off,
"darker than ~0.45-0.55 is carbide". After stretching, the average carbide brightness in
`bse_low` is 0.24-0.34 in Q980_0h_WC but 0.38-0.64 in AsCast, and the matrix is 0.53-0.57 in
Q980_0h_WC. So:
- AsCast_Detail_Nital (held out, cut-off 0.45): carbide averages 0.64, mostly above the cut-off,
  so it predicts 11.1% instead of 62.0%.
- Q980_0h_WC_Detail_Nital (held out, cut-off 0.55): matrix averages 0.54, so much of the matrix
  is counted as carbide, 66.3% instead of 41.7%.
A cut-off chosen per image (e.g. Otsu) or a feature that does not depend on absolute level
should transfer better. That is a hypothesis to test, not a result yet.

**SE views:** carbides are usually also darker, but the contrast is weaker and not reliable:
in AsCast_Detail_Vilella SE the carbide is slightly *brighter* (+0.19 std), and in
AsCast_Overview_Vilella SE there is almost no difference (-0.11 std). So SE alone is a poor
first measurement; it may still help as a second opinion on edges.

**Other things that stand out (by eye):**
- Carbides look smooth and flat; the matrix looks grainy/textured. Texture could be a second cue.
- In AsCast BSE, carbides have thin very dark outlines.
- Some SE images contain rectangular patches of different brightness (e.g. AsCast_Overview_Vilella
  se_low/se_high, Q980_9h_AC_Overview_Nital se_high). We have not checked what causes them.
- Round dark spots in BSE (bright in SE) appear in several regions; the mask does not count them as carbide.
- Low-dwell images are visibly noisier, especially SE low.

## 2026-12-15: BSE first, and what starter Otsu gets wrong

- Alexander looked at all 12 regions: **BSE is almost always clearer than SE.** Decision: measure on BSE; SE is only a second opinion.
- The starter's Otsu mode already picks a cut-off per image. On fast BSE it scores 15.67 pp, still worse than the 14.26 pp training-mean guess.
  Per region (prediction / reference / error, %): AsCast_Detail_Nital 11.0 / 62.0 / 51.1 is the one huge miss;
  AsCast others 3.3-4.0 pp; Q980_0h_WC 12.1-27.0 pp, always too high; Q980_9h_AC 5.7-20.6 pp, always too high.
- By eye, the likely reasons (to be tested): in Q980 the grainy matrix has many dark specks that get counted as carbide;
  in AsCast_Detail_Nital the thin black outlines are the darkest thing, so Otsu splits "black outline vs everything else".

## 2026-12-15: Darkness + smoothness measurement (Alexander chose "smoothness as a 2nd clue")

> **Exploratory result, code removed (Dec 15, 17:43).** Alexander asked to remove this code so we can rebuild it
> together one small step at a time, understanding each step. The numbers below are what the removed version gave;
> treat them as a preview to check against when we rebuild, not as our final result.

**Step 1, does the clue hold?** For each pixel: "roughness" = how much brightness wiggles in a 15-pixel patch
(middle-sized detail only). Score = how often a random carbide pixel is smoother than a random matrix pixel
(1.00 always, 0.50 coin flip), ignoring pixels within 20 px of a carbide edge.
- Slow BSE (10 µs): carbide is smoother in all 12 regions (0.57-1.00; most Q980 regions 0.97-1.00).
- Fast BSE: works in 8 regions, points the wrong way in 4 (0.20-0.38): AsCast_Detail_Nital, AsCast_Overview_Nital,
  Q980_9h_AC_Detail_Nital, Q980_9h_AC_Overview_Nital. All 4 are Nital-etched (maybe a coincidence). Likely the fast-scan noise hides the texture.

**Step 2, the method** (removed file `dark_smooth.py`): turn darkness (after a blur) and smoothness into
ranks within each image (so the overall gray level no longer matters), mix them with a weight, and split with Otsu.
Two settings (blur, weight) are picked on the 2 training specimens only.
Comparison method "darkness": blur + Otsu, blur picked on training specimens.

**Step 3, fair held-out result** (removed script `run_dark_smooth.py`; MAE in pp, averaged per specimen then over 3):

| Method | Fast BSE | Slow BSE |
|---|---:|---:|
| Training-mean guess (bar to beat) | 14.26 | 14.26 |
| Starter fitted threshold | 20.06 | 20.97* |
| Starter Otsu | 15.67 | 14.41* |
| Darkness (blur + Otsu) | 9.95 | 9.42 |
| **Darkness + smoothness** | 11.37 | **4.52** |

*starter "always high" numbers from docs/baseline-results.md.

- On **slow BSE**, darkness + smoothness is off by 4.52 pp on average, about a third of the bar to beat.
  Per held-out specimen: AsCast 5.05, Q980_0h_WC 5.31, Q980_9h_AC 3.21. Largest single misses: Q980_0h_WC_Overview_Nital 13.0, AsCast_Detail_Vilella 10.6.
- On **fast BSE**, smoothness *hurts* (11.37 vs 9.95), matching step 1. Darkness alone is the better first guess there.
- Honest caveat: the 2 settings are picked fairly, but I designed the method (rank idea, roughness patch size)
  after looking at step-1 numbers from all 12 regions. With only 3 specimens, some optimism is possible.
- Slow BSE costs more (10 µs vs 0.3-0.5 µs per pixel). This points to a natural trust rule:
  measure fast BSE with darkness; when unsure, request slow BSE and measure with darkness + smoothness.

## 2026-12-15: Do the masks line up with the images?

Someone looking at `results/views/AsCast_Detail_Nital.png` thought the mask panel looked shifted against the photos.
That would matter a lot (it is our worst region). Check: draw the mask's outline on top of the slow BSE photo
(one-off picture, no code added to the repo) for AsCast_Detail_Nital, AsCast_Detail_Vilella, Q980_0h_WC_Detail_Nital
and Q980_9h_AC_Overview_Nital.
- The downloader crops image and mask with exactly the same window, and checks that all 4 masks of a region are identical.
  It does **not** check that the mask matches what is visible in the photo.
- By eye: in the first three the outline follows the carbide edges closely. **AsCast_Detail_Nital looks aligned**;
  the earlier impression probably came from the side-by-side colors, not a real shift.
- Q980_9h_AC_Overview_Nital is looser: most outlines fit, but a few small outlined areas do not sit exactly on a visible dark patch.
  Could be annotation detail or a small shift; not decided. Worth checking all 12 regions with the outline view before trusting single-region numbers.

## 2026-12-15 (evening): Answer masks line up in all 12 regions

`python scripts/check_alignment.py` draws the edge of the answer mask in pink on all 4 photos of every region
(`results/alignment/`). Why: we grade our method against the mask, so the mask must describe the photo it belongs to.
- **No region has a shifted mask.** The pink line sits on the carbide edges in all 4 photos of all 12 regions,
  so the 4 photos are also lined up with each other. Grading against these masks is fair.
- **Q980_9h_AC Overview (Nital and Vilella) masks are looser:** in places the outline includes a gray ring around a dark
  patch, and a few small outlines at the top of Overview_Nital contain no clear dark patch. Looks like annotation choices,
  not a shift. Errors of a few pp there may partly come from the answer key.
- **Round dark spots** (dark in BSE, bright in SE) are treated inconsistently: inside the carbide mask in
  Q980_9h_AC_Detail_Nital, cut out of it in Q980_0h_WC_Detail_Nital.
- **AsCast_Detail_Nital:** the outline sits on the outer side of the thin black lines around the carbides,
  so those black lines count as carbide.
- All of this is judged by eye, not measured.

## 2026-12-15: Worker 3 physics notes and 12-region visual audit (no code changes)

Written in `notes/01_sem_physics_and_hcci.md` (Microscopy Lesson 2 + source-cited SEM/HCCI physics) and
`notes/02_region_observations.md` (all 12 regions inspected via `results/views/` and 7-class masks in `data/raw/Masks/`).

**Key verified findings (useful for tomorrow's measurement & trust-rule design):**
- **All 6 Nital/Vilella pairs are the same 6 physical spots re-etched** (confirmed in `results/views/` and full-frame raw masks).
  This visually confirms why specimen-held-out folds are mandatory.
- **Dwell split (`data/selection.csv`):** all 6 Nital low-dwell views are **0.3 µs**; all 6 Vilella low-dwell views are **0.5 µs**
  (high dwell is always 10 µs). All 4 regions where fast-BSE smoothness flipped (`AsCast_*_Nital`, `Q980_9h_AC_*_Nital`) are 0.3 µs Nital scans
  with heavy horizontal scan-line noise and pale, flat Nital matrices. *(Hypothesis for Worker 1 to test: check bright-end matrix clipping or noise level at 0.3 µs.)*
- **Why carbides are always darker in BSE:** eutectic $M_7C_3$ carbides contain ~8-9 wt.% light carbon ($Z=6$) plus Cr ($Z=24$) and Fe ($Z=26$),
  giving a lower mean atomic number than the Fe-rich matrix (Goldstein et al., 2018; Castaing's weight-fraction rule).
- **Why starter Otsu misses `AsCast_Detail_Nital` by 51.1 pp (and why the quality gate scores it 0.0 pp risk):**
  deep etched boundary trenches around the carbides form pitch-black outlines (~11% of pixels) darker than both the gray carbides (62%) and bright matrix,
  so Otsu splits "black outlines vs. everything else."
- **Why Darkness + Smoothness has a physical basis — and why it had its two largest slow-BSE misses:**
  our target is `EutecticCarbides_all` only, *not* `SecondaryCarbides_Q980`. Smoothness separates large monolithic eutectic carbides from finely speckled
  martensite + secondary carbides. However, 7-class raw masks confirm that **austenite is also smooth**:
  `Q980_0h_WC_Overview_Nital` (13.0 pp miss) contains large smooth `RetainedAustenite_Q980_0h` patches (`665_Mask.png`), and
  `AsCast_Detail_Vilella` (10.6 pp miss) has a broad smooth `Austenite_AsCast` corner (`239_Mask.png`).
- **Three SEM artifacts identified:**
  1. **Dark rectangles in SE** (`AsCast_Overview_Vilella`, `Q980_9h_AC_Detail_Nital`, `Q980_9h_AC_Overview_Nital`): electron-beam **carbon contamination boxes**
     (strong in shallow 1-10 nm SE, nearly invisible in deeper 10 kV BSE -> strong physics reason to measure on BSE).
  2. **Pitch-black BSE spots that glow brightly in SE** (`Q980_0h_WC_Detail_Nital`, `Q980_9h_AC_Detail_Nital`, `Overview_Nital`s):
     contrast consistent with low-$Z$ non-conductive charging surface contaminants (Goldstein et al., 2018); they vanish in the Vilella scans
     of the same grains (`Q980_0h_WC_Detail`, `Q980_0h_WC_Overview`, `Q980_9h_AC_Overview`), suggesting removable surface debris rather than
     bulk features (exact composition unconfirmed without EDS; reference-mask treatment varies by region, e.g. included inside the carbide
     in `Q980_9h_AC_Detail_Nital` and excluded in the matrix of `Q980_0h_WC_Detail_Nital`). (True pits stay dark in *both* BSE and SE.)
  3. **Bright white SE edge halos / black BSE boundary trenches** (`AsCast_Detail_*`): chemical etching leaves carbides raised in relief.

## 2026-12-16: Worker 3 metadata deep-dive, alignment follow-up, and Wednesday design guides (no code changes)

Added full-dataset metadata notes to `notes/01_sem_physics_and_hcci.md` (Section 8), synced `notes/02_region_observations.md` with
`scripts/check_alignment.py` overlays, and created two Wednesday working guides:
- `notes/03_trust_rule_and_evaluation_guide.md`: plain-language breakdown of `benchmark.py` metrics, why the starter `QualityGate` fails
  (fits 4 weights on 2 specimens -> clips `AsCast_Detail_Nital` to `0.0 pp` risk; reuses stale low-view risk after upgrade), selective prediction /
  Otsu separability $\eta$, and concrete physics-based trust signals for Worker 1 to test today.
- `notes/04_hackathon_rubric_and_figure_plan.md`: official MicHack3 deliverables & judging pillars (Domain Understanding, Physical Significance,
  Solution Robustness), Worker 2's 4-figure + 1-table plan aligned with `scripts/plots_common.py`, and the mandatory limitations checklist.

**New verified discoveries:**
- **~5.4x physical scale jump between Overview and Detail (`Metadata_All_Samples.xlsx`, Helios NanoLab 10 kV):**
  Overview = 600x (**104.2 nm/px** native) vs. Detail = 3,250x (**19.2 nm/px** native), at constant 1.375 nA beam current.
  A fixed 15-pixel smoothness window spans ~5.4x more physical distance in Overview than in Detail (important for Worker 1's window tuning).
- **Separate microscope sessions for Nital vs. Vilella:** all 6 Vilella ROIs were imaged at WD ~6.03-6.29 mm (0.5 µs low dwell);
  all 6 Nital ROIs were imaged at WD ~7.90-8.01 mm (0.3 µs low dwell).
- **Full 774-image archive (`HCCI Dataset`):** covers 4 SEMs (`Helios NanoLab`, `Helios G4 PFIB CXe`, tungsten `VEGA3 XMH`, `Zeiss Gemini`)
  and 3 voltages (5/10/20 kV), but **still only the same 3 specimens** — stay on the 48-image subset for main scoring; cross-SEM/voltage is
  an optional Thursday bonus stress-test only.
- **`Q980_9h_AC_Overview` "gray rings" explained (`results/alignment/Q980_9h_AC_Overview_Vilella.png` & `Nital.png`):**
  the lighter-gray ring around dark carbide cores in BSE merges into **one uniform smooth raised plateau in `se_high`** matching the pink mask outline —
  consistent with solid-state $M_7C_3$ core -> $M_{23}C_6$ outer-shell transformation reported in 26 wt.% Cr HCCI held near 980 °C (less carbon in $M_{23}C_6$
  = lighter BSE contrast). Also verified on overlays: the tiny dark-BSE/bright-SE spot right-of-center in `Q980_9h_AC_Overview_Nital` is circled by the mask, and in
  `Q980_0h_WC_Detail_Nital` the lower-left spot is excluded while the middle-right spot touching the carbide border is absorbed into the carbide mask.
- **Cost geometry reminder (`data/selection.csv`):** `se_low` costs only 0.3-0.5 µs/px (**20x-33x cheaper** than `bse_high` at 10 µs/px) if Worker 1 wants
  to test a nearly-free SE second opinion.


## 2026-12-16: Worker 2, first figures, random seeds 0-19, plan additions

Scripts `scripts/plots_*.py`, output and how-to in `figures/` (see `figures/README.md`). All numbers below come from these scripts run on `results/public` and `results/public_otsu`.
- `tradeoff.png` + `tradeoff_table.md`: error vs cost and error vs coverage, every starter policy; table adds per-specimen MAE, IoU, wrong stops.
- `regions.png` + `region_table.md`: all 12 regions, fast vs slow BSE error, plus the starter gate's predicted risk.
- `random_seeds_table.md`: random upgrade for seeds 0-19, rebuilt from the saved per-region errors with the starter's own
  `budget_matched_random` (seconds instead of 20 x 1m43s runs). Checks: reproduces seed 17 exactly, and seed 0 matches a full benchmark run (15.62 pp).

**Findings**
- Random upgrade over seeds 0-19: Otsu 14.43-15.62 pp (median 14.56), fitted 19.26-21.77 (median 19.85).
  The default seed 17 is the *best* of the 20 for Otsu. Only 5 different outcomes in 20 seeds: the same seed is reused in every
  fold, so the same subset position is picked in all three folds.
- Quality gate vs random at equal cost: fitted gate (22.35) is worse than all 20 seeds; Otsu gate (15.09) is worse than the median seed.
- **The starter gate ranks regions backwards on held-out specimens.** Spearman(predicted risk, real error) over the 12 regions:
  -0.69 for Otsu, -0.16 for fitted. The 4 Otsu regions it trusts most have mean error 27.4 pp; the 4 it trusts least 8.4 pp.
  Our trust rule must at least get this ordering the right way round; worth checking on training folds.
- Slow scan helps some regions a lot (Otsu Q980_9h_AC_Overview_Nital 13.1 -> 1.9; fitted AsCast_Overview_Nital 15.0 -> 3.9)
  and hurts others (fitted Q980_9h_AC_Detail_Nital 4.0 -> 15.2). On average a bit more help in Nital (0.3 µs) regions,
  but signs are mixed in both etchants, so this is not a rule.

**Plan additions (proposed; PLAN.md itself left to Alexander)**
1. One output format: our method writes `roi_results.csv` + `summary.json` like the starter (columns in `figures/README.md`).
   Then Thursday's figures are one command each, not integration work.
2. Compare our policy with random upgrade over seeds 0-19 (median and range), not seed 17 only (docs/evaluation.md point 10).
3. Run several budgets (upgrade fraction 0.25 / 0.5 / 0.75) so the trade-off plot shows a curve (also point 10).
4. Figures start now on the starter results; Thursday only reruns them. Still to do: examples figure (one confident error,
   AsCast_Detail_Nital; one helpful extra view, Q980_9h_AC_Overview_Nital).
5. Freeze the method's settings before the final held-out run and note the time here (point 1), since some design choices
   were made after looking at all 12 regions.

## 2026-12-16 (afternoon): Worker 2, figures now show Alexander's step 2 and step 3

`scripts/plots_convert.py` translates a `measure_*.py` folder (`bse_low.csv` + `bse_high.csv`) into the starter format
(policies `always_low`, `always_high`; every region accepted, no IoU, no risk score), using the starter's own `summarize()`.
`plots_tradeoff.py` and `plots_regions.py` call it automatically. Their default is now step 3, step 2 and starter Otsu;
the starter-only version is `--results results/public results/public_otsu`. How-to in `figures/README.md`.
- Reran Alexander's four runs on this computer: step 2 9.95 / 9.42 pp, step 3 11.37 / 4.52 pp (fast / slow BSE). Same as his.
- **Request to Alexander:** the measure scripts round every region to 0.1 before saving, so our tables can show 9.96 where
  the script printed 9.95. Could the CSV keep unrounded values (round only when printing)? Then the report has one number.

**What the per-region figure shows** (numbers from `figures/region_table.md`)
- Step 3 fixes the worst region: AsCast_Detail_Nital 48.4 pp with step 2 (both scans) -> 14.7 fast / 2.1 slow.
- Step 3 on the fast scan fails on all 4 Q980_9h_AC regions (15.0-27.4 pp); the slow scan brings all 4 to 4.7 pp or less.
  Step 2 gets 0.9-6.6 pp there with either scan. Fits the Dec 15 note that smoothness is unreliable on fast scans.
- Step 3 on the slow scan: 10 of 12 regions within 5 pp. The 2 misses are AsCast_Detail_Vilella (10.6) and
  Q980_0h_WC_Overview_Nital (13.0); the second is also the hardest region for step 2 (23.7 / 22.4) and starter Otsu (27.0 / 27.0).
- So the Dec 15 idea "fast BSE with darkness; when unsure, ask for slow BSE and use darkness + smoothness" matches these
  numbers. Not tested as a policy yet: it needs a label-free "unsure" signal, chosen on training specimens only.

## 2026-12-16: Our measurement, rebuilt step by step (Worker 1)

Rebuilt the exploratory results from Dec 15 in two small beginner-style scripts; numbers match the preview exactly.
Fair test: settings picked on 2 specimens, tested on the 3rd; MAE averaged per specimen, then over the 3.

| Method | Fast BSE (`bse_low`) | Slow BSE (`bse_high`) |
|---|---:|---:|
| Bar to beat: training-mean guess | 14.26 | 14.26 |
| Darkness only: blur + Otsu (`scripts/measure_darkness.py`) | **9.95** | 9.42 |
| Darkness + smoothness ranks (`scripts/measure_dark_smooth.py`) | 11.37 | **4.52** |

- Darkness only: the best blur was always 8, the largest allowed (larger is untested). Biggest misses: AsCast_Detail_Nital 48.4 pp
  (black etched outlines; Otsu splits the wrong way), Q980_0h_WC_Overview_Nital 23.7 pp.
- Darkness + smoothness on slow BSE fixes AsCast_Detail_Nital (2.1 pp off). Its two largest misses (Q980_0h_WC_Overview_Nital 13.0,
  AsCast_Detail_Vilella 10.6) are regions with smooth austenite, which smoothness confuses with carbide (Worker 3, notes/02).
- On fast BSE, speckle makes carbide and matrix look equally grainy, so smoothness hurts (worst in the 0.3 µs Nital scans).

**Decision (Alexander, Dec 16): "fast first, slow if unsure."**
First guess = fast BSE + darkness only (cheap). When the trust rule is unsure, request slow BSE and measure with
darkness + smoothness (about 20-33x the scan time per pixel). Next: build the trust rule that decides when to be "unsure".

## 2026-12-16 (afternoon): Worker 2, examples figure (steps 2, 3 and the 5a warning light)

`scripts/plots_examples.py` -> `figures/examples.png`: our plan "fast photo first, slow photo if unsure" on 3 regions, one per
ending. Masks are rebuilt with Alexander's functions and the settings his scripts saved (checked: same percentages), and each
first guess shows the step 5a warning light from his `nudge_test` (bigger = less sure; no correct answer used).

| Region | First guess: fast, darkness (pp off) | Warning light (pp) | After slow photo: darkness + smoothness (pp off) | Right decision |
|---|---:|---:|---:|---|
| AsCast_Detail_Nital | 48.4 | 2.6 | 2.1 | ask for the slow photo |
| Q980_9h_AC_Overview_Nital | 3.1 | 3.5 | 4.1 | accept |
| Q980_0h_WC_Overview_Nital | 23.7 | 24.1 | 13.0 | abstain |

- **The warning light is confidently wrong on our worst region.** AsCast_Detail_Nital gets the 2nd-lowest warning of all 12
  (2.6 pp) but has the biggest error (48.4 pp): the black etched outlines give Otsu a very clean, wrong split, so a nudge changes
  little. The starter gate made the same mistake (0.0 pp risk). A rule built on the nudge test alone would accept it.
  Idea, not tested on all 12: on the same fast photo, darkness says 13.7% and darkness + smoothness says 47.3%; a big
  disagreement between the two could be a second, label-free warning.
- The warning light gets the other two rows right (3.5 calm, 24.1 alarm).
- **Austenite causes step 3's slow-photo misses, now measured, not only seen** (dataset's 7-class masks): 86.9% of the pixels
  step 3 wrongly adds in Q980_0h_WC_Overview_Nital are retained austenite (rest tempered martensite), and 64.6% in
  AsCast_Detail_Vilella are austenite (rest fresh martensite). Confirms Worker 3's notes/02.

## 2026-12-16 (afternoon): Train a model on the full HCCI dataset? Not now (Worker 2/3)

Checked `Metadata_All_Samples.xlsx` of the full dataset: 777 images, 4 microscopes, 5/10/20 kV, about 92 BSE images per
specimen, 7-class masks, but **still only the same 3 specimens** (AsCast 263, Q980_0h_WC 258, Q980_9h_AC 256 images).
- A fair model would train only on the 2 other specimens in each fold. More photos of the same 2 specimens add no new
  specimen, and our errors come from the specimen gap. So it would not fix the main problem.
- One real upside, kept for later: the 7-class masks would let a model learn "austenite" as its own class, which is exactly
  step 3's measured weak spot (see the examples entry above).
- Costs now: about 1.5 days left, no PyTorch or scikit-learn installed, 2 GB laptop GPU, no ML experience (TEAM.md),
  the Dec 15 "simple methods before ML" decision, and the measurement is Worker 1's area.
- **Decision: finish the trust rule first.** Later options: a small pixel classifier with an austenite class (needs Alexander's OK),
  or the full dataset as the optional stress test on other microscopes and voltages (no training needed).

## 2026-12-16 (afternoon): Worker 2, check of the warning lights 5a and 5c on all 12 regions

`scripts/plots_warnings.py` -> `figures/warnings.png` + `warnings_table.md`. Rebuilt with Alexander's functions and the settings
his scripts saved (checked against his saved guesses). Uses the answers only to check the lights, but looks at all 12 regions,
so it is a diagnostic: thresholds and any combination must be chosen on training specimens (step 5b).
- Both lights order the regions only weakly by real error: Spearman +0.14 each (12 regions).
- **They fail on different regions.** Nudge (5a) misses AsCast_Detail_Nital (warning 2.6, error 48.4) but catches
  Q980_0h_WC_Overview_Nital (24.1, error 23.7). Disagree (5c) catches AsCast_Detail_Nital (33.7) but misses
  Q980_0h_WC_Overview_Nital (6.9). Worth testing both together in 5b.
- Disagree gives false alarms on all 4 Q980_9h_AC regions (15.7-30.5) where the first guess is fine (1.0-5.6 pp): there it is
  darkness + smoothness that is fooled on the fast photo (15.0-27.4 pp off). In "slow if unsure" such a false alarm costs beam
  time, not accuracy: slow photo + step 3 is 4.7 pp or better on all 4.
- Accepting the calmest first guesses (12 regions pooled): with the disagree light the accepted error stays below random order
  (about 9.95 pp) at every coverage under 100%; with the nudge light it is above random from 17% to 67% coverage, because our
  worst region is its 2nd calmest.

## 2026-12-16: Trust rule "fast first, slow if unsure" (Worker 1, steps 5-6)

**Warning lights** (computed from the fast BSE photo only; real errors used only to check them):
- 5a, nudge test (`scripts/trust_nudge.py`): move the Otsu cut-off ±0.04 and see how much the carbide % moves.
  Catches Q980_0h_WC_Overview_Nital (warning 24.1, error 23.7) but **misses AsCast_Detail_Nital** (warning 2.6, error 48.4):
  the split there is very clean, just the wrong split (black outlines vs everything). It checks "is the split clean?", not "is it right?".
- 5c, two methods disagree (`scripts/trust_disagree.py`): |darkness-only − darkness+smoothness| on the same fast photo.
  **Catches AsCast_Detail_Nital** (13.7% vs 47.3%, top warning) but misses Q980_0h_WC_Overview_Nital (both methods fooled alike).
  False alarms on Q980_9h_AC, where smoothness fails on fast photos. The two lights catch different failures.

**Rule (step 6, `scripts/trust_rule.py`):** fast guess = darkness only; if nudge > N OR disagree > D, buy slow BSE and use darkness+smoothness.
N, D picked per fold on the 2 training specimens: lowest training error while buying slow photos for at most half the regions.
The rule decides region by region (sequential, not a batch ranking).

| Policy (MAE, pp; per specimen then averaged) | Slow photos | MAE |
|---|---:|---:|
| Always fast | 0 / 12 | 9.95 |
| **Our trust rule** | 7 / 12 | **6.03** |
| Random upgrade, same number of slow photos per specimen (exact average over all random picks) | 7 / 12 | 7.61 |
| Always slow | 12 / 12 | 4.52 |

- Beating random at the same number of photos shows the lights pick the *right* regions, not just more of them.
- Worst single error drops from 48.4 (always fast) to 13.0 pp.
- Caveats: Q980_9h_AC bought 4/4 slow photos (budget only applies when choosing N, D on training);
  AsCast_Detail_Vilella got worse with the slow photo (0.1 → 10.6, smooth austenite); only 3 specimens, so numbers are shaky.
- Still to do (from Worker 3's notes/03): sweep several budgets for a curve, report wrong-stop rate (accepted with error > 5 pp),
  add "give up" (abstain), and write results in the starter format so Worker 2's figures pick them up.

## 2026-12-16: "Give up" (abstain): honest negative result (Worker 1, step 7)

**Question:** after the slow photo there is no better photo to buy. Can we tell when the slow answer is still wrong, and give up instead?

- 7a (`scripts/trust_after_slow.py`): two candidate lights on the slow photo, (1) darkness-only vs darkness+smoothness,
  (2) how far the slow answer moved from the fast guess. **Neither works.** The top warning is AsCast_Detail_Nital (50.6 pp)
  whose slow answer is excellent (2.1 pp off): the disagreement comes from darkness-only being wrong. The two truly bad slow
  answers (AsCast_Detail_Vilella 10.6, Q980_0h_WC_Overview_Nital 13.0) get medium warnings (10.6, 9.4), like good regions (10.9, 10.4).
  Lesson: a disagreement says *something* is wrong, not *which* method. Before the slow photo that is fine (buy the better photo either way);
  after it, acting on it would throw away good answers.
- 7b (`scripts/check_austenite_se.py`, uses the 7-class masks, diagnostic only): our bad slow answers count smooth austenite as carbide.
  In **Q980_0h_WC**, austenite is clearly brighter than carbide in SE (e.g. Overview_Nital se_low 0.57 vs 0.34, se_high 0.56 vs 0.22),
  more than in BSE. In **AsCast**, BSE already separates them (austenite 0.67-0.88 vs carbide 0.38-0.65); SE barely does and in
  AsCast_Detail_Vilella reverses. The AsCast_Detail_Vilella mistake comes from smoothness overruling darkness.

**Decision (Alexander, Dec 16): no give-up rule.** An SE light would target one region per sample and could not be fairly tested
with 3 specimens (high overfitting risk). Our method therefore always reports a number (coverage 100%); decisions are only
accept vs buy the slow photo. Known blind spot for the write-up: **smooth austenite looks like carbide to the smoothness clue**;
SE contrast is a promising but untested fix for Q980_0h_WC-like material.

## 2026-12-16: Budget curve (Worker 1, step 8)

- 8a (first version): limiting how many *training* regions may get a slow photo did not control how many the hidden
  sample got (0% budget still bought 2, every other budget bought 7). Not a usable cost dial; replaced.
- 8b (`scripts/trust_budget_curve.py`): **worry score** = the bigger of the two warning lights (both in pp).
  For budget k, buy slow photos for the k most worrying regions of each sample (batch ranking within a sample;
  the step 6 rule stays our sequential, one-region-at-a-time rule). Measurement settings still picked on training samples only.

| Slow photos | Worry order | Random, same k (exact average) | Perfect (hindsight, uses answers) |
|---:|---:|---:|---:|
| 0 / 12 | 9.95 | 9.95 | 9.95 |
| 3 / 12 | **5.29** | 8.59 | 4.96 |
| 6 / 12 | 4.61 | 7.24 | 3.73 |
| 9 / 12 | 4.81 | 5.88 | 3.24 |
| 12 / 12 | 4.52 | 4.52 | 4.52 |

- Worry order beats random at every budget in between. Its first pick per sample is AsCast_Detail_Nital, Q980_0h_WC_Overview_Nital
  and Q980_9h_AC_Overview_Nital.
- **Headline:** 3 slow photos (one per sample) give 5.29 pp vs 4.52 pp for buying all 12. Scan time summed over the 12 regions
  (µs per pixel): 12 fast photos = 6 × 0.3 + 6 × 0.5 = 4.8; plus 3 slow = 34.8; plus 12 slow = 124.8. So about 28% of the
  scan time for nearly the same accuracy.
- 6 → 9 photos gets slightly worse (4.61 → 4.81): the extra slow photos hit regions where smoothness confuses austenite with carbide.

## 2026-12-16: Results in the starter format + wrong-stop rate (Worker 1, step 9)

`python scripts/save_trust_results.py` writes `results/trust_rule/roi_results.csv` and `summary.json` in the starter's format
(averages by the starter's own `summarize()`, tolerance 5 pp). Same MAE as our own scripts (cross-check).

| Policy | MAE (pp) | Wrong stops (accepted & > 5 pp off, of all 12) | Cost (µs per pixel, mean per region) |
|---|---:|---:|---:|
| always_low (fast, darkness) | 9.95 | 58% | 0.40 |
| worry_top1 | 5.29 | 50% | 2.90 |
| worry_top2 | 4.61 | 33% | 5.40 |
| worry_top3 | 4.81 | 25% | 7.90 |
| trust_rule (step 6, sequential) | 6.03 | 50% | 6.23 |
| always_high (fast + slow, dark+smooth) | 4.52 | 17% | 10.40 |

- Coverage is 1.0 for every policy (no give-up), so every answer >5 pp off is a wrong stop. Average error and wrong stops
  tell different stories: worry_top1 has a good average but still hands in 6 of 12 answers that are 5-10 pp off.
- `low_risk_score_pp` holds our worry score (bigger of the two warning lights, from the fast photo). `iou` is empty (no masks saved).

### Note for Worker 2 (figures)
- Make our results on your laptop (results/ is not in git):
  `python scripts/save_trust_results.py` (about a minute). It needs `data/processed` and the measure/trust scripts in `scripts/`.
- Then e.g. `python scripts/plots_tradeoff.py --results results/trust_rule results/public_otsu`.
  New policy names: `trust_rule`, `worry_top1`, `worry_top2`, `worry_top3` (plus `always_low`, `always_high`).
- There is no `random_upgrade` / `quality_gate` in our file. The fair random comparison at the same number of slow photos
  (exact average over all random picks, so no seeds needed) is in `results/trust_rule/budget_curve.csv`
  from `python scripts/trust_budget_curve.py`: columns slow_photos, worry_order_mae_pp, random_mae_pp, perfect_mae_pp.
  That table is the natural "error vs cost" curve: our worry order vs random vs perfect hindsight.

## 2026-12-16 (afternoon): Worker 2, figures and results table follow steps 8b and 9

- The figures read the step 9 policies (`trust_rule`, `worry_top1-3`, `always_low/high`). `scripts/plots_trust_rule.py` recomputes
  them with Alexander's functions, adds IoU (rebuilt masks) and per-region details (`results/trust_rule_full/decisions.csv`), and
  stops if a row differs from `results/trust_rule/roi_results.csv` or the curve from `budget_curve.csv`. Checked: identical.
- Random control everywhere = exact average (same as `budget_curve.csv`) plus the starter's own procedure for seeds 0-19,
  computed from the rows, so `--results results/trust_rule` works as well (no IoU then).

| Policy | Slow photos | MAE | Random, exact average | Random, seeds 0-19 (min-max) | Best possible (uses answers) |
|---|---:|---:|---:|---:|---:|
| worry_top1 | 3 / 12 | 5.29 | 8.59 | 5.97-10.24 | 4.96 |
| worry_top2 | 6 / 12 | 4.61 | 7.24 | 4.99-9.26 | 3.73 |
| trust_rule | 7 / 12 | 6.03 | 7.61 | 5.05-9.71 | 4.55 |
| worry_top3 | 9 / 12 | 4.81 | 5.88 | 4.24-8.50 | 3.24 |

- worry_top1 and worry_top2 beat even the luckiest of the 20 random seeds; worry_top3 and the trust rule beat the random
  average but not every seed. With 3 specimens, write "better than random on average", not "always".
- The trust rule spends its slow photos unevenly (2 / 1 / 4 per specimen). It buys all 4 Q980_9h_AC regions although 3 of their
  4 fast answers were already within 5 pp (that specimen only goes 3.38 → 3.21 pp): disagree is high there because step 3 on
  the fast photo is far off for this specimen (MAE 21.23 pp), not because the first guess is. In AsCast it buys
  AsCast_Detail_Vilella (nudge 9.8 > N = 7.5; error 0.1 → 10.6) and keeps AsCast_Overview_Vilella fast (disagree 15.0 ≤ D = 25;
  10.1, slow would be 2.9). That one swap is the whole gap between 6.03 and the best possible 4.55 with the same 7 photos.
- The worry score orders the 12 regions better than either light alone: rank agreement with the real error +0.31, against
  +0.14 for nudge and for disagree (`figures/warnings_table.md`).
- IoU: darkness only has a higher IoU (0.70 fast, 0.72 slow) than darkness + smoothness on the slow photo (0.66), despite a
  much larger MAE (9.95 / 9.42 vs 4.52). The area-fraction error forgives errors that cancel out; one sentence for the limits.
- Starter: the Otsu quality gate (15.09) is no better than random (15.04, seeds 14.43-15.62); the fitted-threshold gate (22.35)
  is worse than every random seed (19.26-21.77).
- Updated: `tradeoff.png` (worry order and trust rule vs random with the seed band; best possible is in the tables only, the
  chart has no room for it), `regions.png` (ring = trust rule), `examples.png` (same three stories), `warnings.png` (+ worry
  curve). New: `results_table.md` / `.csv` (one table for the report) and `trust_rule_decisions.md`. Run order in `figures/README.md`.

## 2026-12-16 (late afternoon): Worker 2, SE fix for the austenite blind spot (TASK_SE_FIX.md)

Revised 17:00 after an independent review. No number in the first version (commit cd0a592) was wrong, but two sentences were:
"all three specimens better" and "the gain is mostly a smaller answer". Both are corrected here, and a stress test is added.

Question: does the SE photo fix step 3's austenite blind spot when tested fairly? Fair test as in step 3: one specimen hidden,
every setting picked on the other two, same 12 slow BSE photos. The SE photo is the slow `se_high` unless a line says fast `se_low`.

**Short answer: no fix we can trust.** Idea 1 (SE as a third clue) gives no fair gain, and the honest trap happened: with
Q980_0h_WC hidden, the other two specimens pick "no SE". Idea 2 (SE veto) does lower the fair error in the test as specified
(4.52 → 3.06), but part of that is a changed blur, the gain is gone when one training region is removed (4.89), and only in
Q980_0h_WC_Overview_Nital does the veto really erase austenite (13.0 → 6.1 pp off, still above 5).

| Method (fair test, MAE in pp) | AsCast | Q980_0h_WC | Q980_9h_AC | Average |
|---|---:|---:|---:|---:|
| Step 3 (slow BSE, no SE) | 5.05 | 5.31 | 3.21 | 4.52 |
| Idea 1: SE darkness as a third clue, share picked on training | 6.44 | 5.31 | 3.21 | 4.99 |
| Idea 2: SE veto; blur, darkness weight and veto share picked together on training | 3.21 | 3.40 | 2.56 | 3.06 |
| Idea 2, but step 3's blur and weight kept, only the veto share picked on training | 3.21 | 5.20 | 3.12 | 3.84 |
| Idea 2 with the fast SE photo (`se_low`), picked together | 3.62 | 3.68 | 2.40 | 3.23 |
| Idea 2 with the fast SE photo, step 3's blur and weight kept | 3.62 | 5.16 | 3.09 | 3.96 |
| Control A: the same veto from the BSE photo itself (no SE photo) | 9.23 | 4.94 | 3.21 | 5.79 |
| Control B: blind shrink of step 3's answer (no pixel looked at) | 3.06 | 5.69 | 3.21 | 3.99 |

| Problem region (pp off) | Step 3 | Idea 1 | Idea 2 (picked together) | Idea 2, fast SE |
|---|---:|---:|---:|---:|
| Q980_0h_WC_Overview_Nital | 13.0 | 13.0 | 6.1 | 6.6 |
| AsCast_Detail_Vilella | 10.6 | 4.2 | 0.9 | 2.0 |

### Details

- **Idea 1 (`scripts/se_fix_third_clue.py`): no gain, 4.99 vs 4.52.** Mix = (1 - share) x step 3's mix + share x SE darkness
  rank. With Q980_0h_WC hidden, AsCast + Q980_9h_AC pick share 0, so its worst region stays at 13.0. With AsCast hidden, the
  Q980 pair picks share 0.25: AsCast_Detail_Vilella improves (10.6 → 4.2) but AsCast_Detail_Nital breaks (2.1 → 13.8). Forcing
  share 0.25 helps Q980_0h_WC (3.92) and wrecks Q980_9h_AC (9.70). NOT FAIR: even one setting picked with all 12 answers
  chooses share 0. With the fast SE photo every fold picks share 0, so the result is step 3 itself (4.52).
- **Idea 2 (`scripts/se_fix_veto.py`): 4.52 → 3.06 in the test as specified.** Veto = erase from the carbide map the brightest
  X% pixels of the SE photo. Training picks X = 30-40%. Forced X = 10 / 20 / 30 / 40 / 50% gives 4.10 / 3.75 / 2.92 / 2.95 / 4.83,
  so 50% is already worse than step 3. NOT FAIR: one setting picked with all 12 answers also takes X = 30% (2.92).
- **What the 3.06 is made of (`scripts/se_fix_veto_robust.py`, part 1).** In two folds the training specimens also move the blur
  from 4 (step 3) to 2. With the veto's blur and weight but the veto switched off, the specimens are 5.05 / 4.96 / 2.33 = 4.11
  (a look, not a fair pick). So about 0.4 pp of the gain is the blur and about 1.0 pp is the erasing: AsCast 5.05 → 3.21,
  Q980_0h_WC 4.96 → 3.40, and Q980_9h_AC 2.33 → 2.56, slightly WORSE (it has no austenite). With step 3's own blur and weight
  kept and only the veto share picked on training (the veto as the brief words it) the result is 3.84, and there the honest
  trap closes: with Q980_0h_WC hidden, training picks only X = 10% and Q980_0h_WC_Overview_Nital stays at 11.1.
- **The 3.06 is not stable (parts 2 and 3).**
  - One training region missing, in all 8 ways, settings picked on the other 7: the veto gives AsCast 3.21 to 10.36 (average
    7.44), Q980_0h_WC 3.05 to 5.20 (4.65), Q980_9h_AC 2.56 to 2.59 (2.58). Average 4.89, against 4.51 for step 3 treated the same
    way. Fast SE photo: 4.50 against 4.51.
  - SE photo put in the wrong place (upside down, mirrored, shifted 50 px; 7 ways), same fair test: 3.06 to 4.97, middle one
    4.14. One wrong place also gives 3.06 and another 3.19. Wrong places at least as good as the real photo: AsCast 2 of 7,
    Q980_9h_AC 5 of 7, Q980_0h_WC 0 of 7 (best 4.23, real 3.40). So only the Q980_0h_WC gain needs the SE photo to lie where it
    belongs. In the other two specimens a photo in the wrong place does as well.
- **Which pixels the veto erases (`scripts/se_fix_veto_check.py`).** Uses the answer masks and the 7-class masks to describe
  only; no setting is picked with them. "Veto off" = the map with the veto's own blur and weight before anything is erased
  (for Q980_0h_WC that is blur 2; step 3's own map there has blur 4, 13.9% austenite and IoU 0.50).

| Region | Austenite counted as carbide, % of photo, veto off → on | Erased: not carbide / true carbide, % of photo | IoU, veto off → on |
|---|---|---|---|
| Q980_0h_WC_Overview_Nital | 14.1 → 6.5 | 7.8 / 0.2 | 0.49 → 0.61 |
| AsCast_Detail_Vilella | 11.4 → 10.9 | 1.9 / 9.7 | 0.61 → 0.47 |

- Reading that table: Q980_0h_WC_Overview_Nital is a clear fix (about half of the wrongly counted austenite erased, almost no
  carbide). AsCast_Detail_Vilella is not: the veto erases true carbide and leaves the austenite, so the area is right because
  two mistakes cancel (fits step 7b: in this region the SE contrast is reversed). Other regions with much austenite:
  AsCast_Overview_Vilella is a partial fix (15.3 → 11.6; erased 3.8 / 0.4), AsCast_Overview_Nital is not (15.7 → 14.5; erased
  2.7 / 3.3). IoU with the same blur, veto off → on: all 12 regions 0.64 → 0.64, AsCast 0.56 → 0.51, Q980_0h_WC 0.74 → 0.77,
  Q980_9h_AC 0.63 → 0.64. Answers more than 5 pp off: 2 of 12 before (10.6 and 13.0) and 2 of 12 after (6.1 and a new one,
  AsCast_Detail_Nital 2.1 → 9.1), so the worst answer goes from 13.0 to 9.1.
- **Controls.** B: making step 3's answer smaller without looking at any pixel gives 3.99. That is about a third of the veto's
  gain (0.53 of 1.46 pp), all of it in AsCast (3.06, as good as the SE veto's 3.21); in Q980_0h_WC it is worse than step 3
  (5.69). A: the BSE veto removes almost all austenite counted as carbide in AsCast (AsCast_Overview_Nital 15.7 → 0.6% of the
  photo; AsCast IoU 0.56 → 0.65), yet the area error gets worse (AsCast_Overview_Nital 4.6 → 10.9; AsCast 9.23).
- **Side finding: step 3's area numbers lean on mistakes that cancel.** In the two AsCast overviews step 3 wrongly adds 17.3%
  and 15.6% of the photo (austenite: 15.7% and 15.3%) and misses 12.7% and 12.8% real carbide, yet lands 4.6 and 2.9 pp off.
  The Q980_9h_AC overviews do the same without austenite (add 3.6%, miss 7.7% and 6.3%). Worth one sentence in the limits.
- **Fast SE photo (`se_low`): the same picture.** 3.23 picked together, 3.96 with step 3's blur and weight, 4.50 with one
  training region missing; Q980_0h_WC_Overview_Nital 14.1 → 7.1, erased 7.2 / 0.2, IoU 0.49 → 0.60. Cost: `data/README.md` says
  the replay "treats every requested image as a separate charged observation", so `se_high` would be a second 10 µs/px scan,
  while `se_low` costs 0.3-0.5 µs/px like the fast BSE photo.
- **Caveats.** 3 specimens, and the 12 regions are 6 physical spots etched twice (earlier note in this file). The answer masks
  were made "with SE and BSE contrast; this can favor a detector" (`data/README.md`), which may flatter any method that uses
  SE. Two ideas were tried. The first veto run was done once as first written (shares 0-50% fixed before the run); the row
  with step 3's blur and weight, the stress test and the `se_low` runs were added after seeing that result. The SE photo is
  blurred as much as the BSE photo, also the noisier `se_low`; no other blur was tried.
- **Review.** Three independent reviewers checked this work; one rebuilt every fair row with separate code. They found no leak
  and no wrong number. Their criticism of the wording led to this revision and to `se_fix_veto_robust.py`.
- **For Worker 1 to decide.** Facts: the veto passes the fair test as specified (3.06; 3.23 with the cheap fast SE photo), but
  not the stress test, and only the Q980_0h_WC part of the gain needs the SE photo. Suggestion from Worker 2's Claude: keep it
  out of the trust rule and write it up as a tested idea ("SE as a third clue: no gain. SE veto: lower area error in this one
  test (4.52 → 3.06), not stable; a real austenite fix in Q980_0h_WC_Overview_Nital only").
- Run from the repository root, 2-3 minutes each: `python scripts/se_fix_third_clue.py`, `python scripts/se_fix_veto.py`,
  `python scripts/se_fix_veto_check.py`, `python scripts/se_fix_veto_robust.py`. Add `se_low` at the end of a command for the
  fast SE photo. Results land in `results/se_fix/`.

## 2026-12-16 (evening): Decision, the SE veto stays out of our method (Worker 1)

**Decision (Alexander, Dec 16): we keep the SE veto OUT of our method.** We report it as a tested idea that was not robust.
The SE veto means: erase from the carbide map the pixels that are brightest in the SE photo. All numbers below are from
Worker 2's SE fix entry above.

It looked good in the first fair test (4.52 → 3.06 pp), but it did not survive two checks:
1. **The gain falls apart when one training region is left out.** With settings picked on 7 training regions instead of 8, the
   veto averages 4.89 pp, against 4.51 pp for our method without the veto, treated the same way. The gain is gone.
2. **In two of the three specimens, an SE photo put in the wrong place works about as well as the right one.** Of 7 wrong places
   (upside down, mirrored, shifted), 2 were at least as good as the real photo in AsCast and 5 in Q980_9h_AC. So there we cannot
   say the gain comes from what the SE photo shows. Averaged over the specimens, the wrong places give 3.06 to 4.97 pp
   (middle one 4.14).

**The exception, to be fair to the idea:** in Q980_0h_WC no wrong place was as good (best 4.23, real photo 3.40), and in
Q980_0h_WC_Overview_Nital the veto really does erase austenite (13.0 → 6.1 pp off). One specimen is too little to build a rule on.

**What this changes:** nothing in the method or its numbers (5.29 pp with 3 slow photos, 4.52 pp with all 12). Smooth austenite
stays our known blind spot.

## 2026-12-16 (evening): Pre-submission check, fairness and photo positions (Worker 1)

No method or result changed. Checked in a fresh clone with a new environment: all our `measure_*` and `trust_*` scripts give the
numbers in `figures/results_table.md` (all 6 decision policies: MAE, cost and wrong stops identical).

- **The hidden answers cannot leak into our decisions, now tested automatically** (`tests/test_our_method.py`). The test turns the
  hidden specimen's answers upside down and checks that no setting, limit, guess or decision changes. It runs on made-up photos,
  and it does fail when we plant a leak on purpose.
- **What the test cannot show:** we designed the method itself (the smoothness clue, the two lights, "take the bigger one") after
  looking at numbers from all 12 regions. Also, the limits N and D are picked on training errors that use blur and weight picked on
  those same training regions, so those training errors are a bit too good. That is not a leak from the hidden specimen, but it
  can make N and D less well chosen. We did not test how much.
- **Credit we had missed:** the nudge light is the same idea as the starter's `stability` feature (cut-off ±0.04, one of the three
  inputs of its quality gate, `src/reliable_sem/core.py`). Now credited in README and `trust_nudge.py`.
- **The photos of one region are not perfectly on top of each other.** This corrects the Dec 15 note "the 4 photos are also lined up
  with each other", which was judged by eye. Measured by matching edges (one-off check, no code added): the fast BSE photo is
  within about 7 pixels of the slow one in 10 of 12 regions, but about 15 pixels off in Q980_0h_WC_Overview_Nital and 11 in
  Q980_9h_AC_Detail_Nital (of 1024). The slow SE photo is within about 7 pixels in 11 of 12 (AsCast_Detail_Nital about 18, a weak
  match).
- **Does that matter? Not for the carbide %.** Using the full-size masks, the true carbide % of the area the fast photo really
  shows differs from our answer key by at most 0.4 pp (average 0.13 pp). IoU of fast answers may come out slightly too low in
  those two regions; not measured.

## 2026-12-16 (evening): Licence for our own code (Worker 1)

**Decision (Alexander, also for Bogdan, Dec 16): our additions are MIT, like the starter.** Until now `LICENSE` covered only the
starter's code. Both our names are now in `LICENSE` and `CITATION.cff`; the starter's copyright line stays, as MIT requires, and
the starter and the HCCI dataset are listed as references. The dataset and the photos from it in `figures/` stay CC BY 4.0.

## 2026-12-16 (evening): To do for Worker 2 (Bogdan + Claude), from Worker 1

Found while checking everything before we submit. These are your files, so nothing was changed in them.

1. **Must fix, before the summary goes to Google Docs:** the legend in `figures/tradeoff.png` (`"rule"` in `scripts/plots_tradeoff.py`)
   says "One region at a time: trust rule, quality gate". That is only true for our trust rule. The starter's quality gate ranks all
   regions of a specimen together ("batch allocation policy", `docs/evaluation.md` point 5), and the judges know that code.
   Suggested text: "Decision rule: trust rule, quality gate".
2. **Please do:** mark `report/summary.md` and `report/video_script.md` as old drafts at the top, with a link to the `_simple`
   versions, so nobody reads the wrong one.
3. **Optional:** in `video_scene1.png` the slow photo sits about 15 pixels lower than the fast one (see the photo positions note
   above). Moving one cut-out by 15 pixels would line them up.

Good to know: problems 1-3 in `report/fresh_clone_check.md` are fixed in README. `report/video_script_simple.md` got small
changes (beam time is 3.6 times, not "almost four"; picture names; two judge answers), so pull before you edit it. Our own code
is now MIT, with both our names in `LICENSE` and `CITATION.cff`.

## 2026-12-16 (evening): Worker 2, the to-do list above is done

1. **Legend in `figures/tradeoff.png`:** now "Decision rule: trust rule, quality gate". Nothing else in the picture changed, and
   `tradeoff_table.md` came out the same. Paste the new picture into Google Docs. The same wrong words were in two comments
   (`scripts/plots_tradeoff.py`, `scripts/plots_regions.py`); they now say that the gate ranks the regions of a specimen together.
2. **Old drafts:** `report/summary.md` and `report/video_script.md` start with "OLD DRAFT. Do not use this file." and a link to
   the `_simple` version.
3. **`figures/video_scene1.png`:** `scripts/plots_video_scene1.py` now measures the shift itself (it tries every shift up to 30
   pixels and keeps the best match). In Q980_0h_WC_Overview_Nital the slow photo sits 15 pixels lower and 4 pixels further right
   than the fast photo, the same as your "about 15". The slow photo is cut at the matching place, so the two photos line up.

## 2026-12-16 (evening): Worker 2, the random control: 20 seeds are only a few different picks

**What I found.** For "random, same slow photos" we showed two things: the exact average over all random picks, and the best
and worst of seeds 0-19 (the starter's own random procedure). The seeds range is narrower than the real range of random picks.
The starter uses the same seed in every fold, so the picks in the three specimens are tied together. With one slow photo per
specimen the 20 seeds give only 4 different results (5.97, 8.97, 9.19 and 10.24 pp). An independent reviewer found this while
checking the new video picture for scene 5; I confirmed it with my own run. The tied seeds were already noted for the starter's
gate in my "first figures" entry above ("Only 5 different outcomes in 20 seeds"). New here is what it means for our own claim.

**The numbers without seeds.** `scripts/plots_random_seeds.py` now tries EVERY possible random pick (for one slow photo per
specimen: 4 × 4 × 4 = 64 picks). The results are in three random columns at the right of `figures/results_table.md`:

| Our choice | Our MAE (pp) | Random: seeds 0-19 (different outcomes) | Random: all possible picks | Picks better than ours |
|---|---:|---:|---:|---:|
| Worry order, 1 slow photo per specimen | 5.29 | 5.97–10.24 (4) | 4.96–11.23 | 2 of 64 |
| Worry order, 2 per specimen | 4.61 | 4.99–9.26 (5) | 3.73–10.75 | 23 of 216 |
| Trust rule | 6.03 | 5.05–9.71 (6) | 4.55–10.69 | 8 of 24 |
| Worry order, 3 per specimen | 4.81 | 4.24–8.50 (4) | 3.24–9.51 | 20 of 64 |

**What this means.**
- Nothing in the method or in its numbers changes. The random *averages* (8.59, 7.24, 7.61, 5.88 pp) were exact before and
  stay the same. No other number in the results table changed (checked cell by cell against the committed table).
- "Better than all 20 random seeds" is literally true for 1 and 2 slow photos per specimen, but it says less than it sounds.
  The exact statement for our headline: **only 2 of the 64 possible random picks are better than ours.**
- With more slow photos the worry order is less special: 23 of 216 random picks are better with 2 per specimen (about 1 in 9),
  20 of 64 with 3 per specimen (almost 1 in 3). For the trust rule it is 8 of 24 (1 in 3).
- So with one slow photo per specimen the lights beat chance (only 2 of 64 random picks are better), and less clearly with
  more. Most of that gap is one region, AsCast_Detail_Nital (48.4 → 2.1). In Q980_9h_AC the first pick was slightly worse than
  a random one (3.63 against 3.34).

**What I changed.** `scripts/plots_random_seeds.py` (new function `all_random_picks`; it stops if the average of all picks is
not the exact average we already show, or if a policy's answer in a region is neither the fast nor the slow answer),
`scripts/plots_results_table.py` (three random columns instead of one; it stops if the seeds range is not narrower than the
range of all picks), `figures/results_table.md` and `.csv`, `figures/README.md`. The video picture `figures/video_scene5.png`
shows only the random average, no seeds range.

**Open, for Alexander to decide.** The shaded band and the thin bars in `figures/tradeoff.png` (Figure 1 of the summary, also in
the README) still show the seeds range. So do the seeds columns of `figures/tradeoff_table.md` and
`figures/trust_rule_decisions.md`.
- Option A: leave the figure. Its own note already says "band or bar = range over seeds 0-19". Then only the caption in the
  summary needs a change (point B2 in the fix list below).
- Option B (my recommendation): the band shows all possible random picks. Then our line lies inside the band everywhere, in its
  lower part (today it is below the band at 1 and 2 slow photos per specimen). It looks less impressive, but it is the true
  picture.
If I hear nothing, it stays A. B takes a few minutes; tell worker 2.

**Also for Alexander.** `report/summary_number_check.md` is a fix list for `report/summary_simple.md` (text of 19:05): every
number in the summary is right, 2 sentences are wrong and 11 places give the reader the wrong idea, each with a suggested
sentence. The places about random runs are B2 and B3 there. Its part D lists the same points in
`report/video_script_simple.md` and in the "Known limits" of `README.md`.

## 2026-12-16 (evening): Worker 2, Figure 1: Alexander chose option B

This closes the open question in my note above ("Open, for Alexander to decide").

- **Decision (Alexander, Dec 16):** the shaded band and the thin bars in `figures/tradeoff.png` show all possible random picks,
  not seeds 0-19.
- **What the picture shows now:** band and bars reach from the luckiest to the unluckiest random pick. These are the numbers of
  the column "Random: all possible picks, min–max MAE" of `figures/results_table.md`: worry order 4.96–11.23, 3.73–10.75 and
  3.24–9.51 (1, 2, 3 slow photos per specimen), trust rule 4.55–10.69, the starter's quality gate 14.00–16.08. Our worry-order
  line is inside the band, in its lower part. The note inside the figure says "band or bar = their full range, from lowest to
  highest error".
- **How to read it:** a worry-order point cannot be below the band, and a star cannot be below its bar. Between the three
  worry-order points the band is only a straight line.
- **What did not change:** no marker, no number label and no table number. `figures/tradeoff_table.md` is byte for byte the
  same. Like `figures/trust_rule_decisions.md` it keeps its seeds 0-19 column (the challenge asks for seeds, docs/evaluation.md
  point 10). One side effect: the error axis has ticks every 3 instead of every 2, because the starter's bar got taller.
- **Checked:** three independent checkers recomputed the ends of the band and of the bars from the saved results, measured them
  in the picture and read every label. All agree, and all labels are readable.
- **Changed:** `scripts/plots_tradeoff.py`, `figures/tradeoff.png`, `figures/README.md` (commit `7571094`).
- **For the summary (Alexander):** paste the new picture into Google Docs. The caption of Figure 1 ("Diamonds and shaded band:
  random picks.") is true as it is. But "The luckiest of 20 random runs reached 5.97" and "(best: 5.05)" stand right above the
  figure, and the figure now shows 4.96 and 4.55 at these two places. The replacement sentences are B2 and B3 in
  `report/summary_number_check.md`. Point B2 there no longer suggests a new caption: that suggestion was written for option A.

## 2026-12-17 (midday): Judge-style polish, no method or number changes (Worker 1)

- Summary: added IoU (the challenge asks for it), the per-specimen result of the worry order against random, "all our code was
  written during the hackathon", and the open optional points B6, B8, B9 and B10 of `report/summary_number_check.md`. Still 2 pages.
- README now opens with our title, team, headline result and where to look; the starter's text is marked as such.
- The Colab notebook now clones this repository instead of the starter.

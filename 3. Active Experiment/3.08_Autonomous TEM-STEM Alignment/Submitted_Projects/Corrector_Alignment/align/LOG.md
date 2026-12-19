# Challenge 3.8 corrector: results log

Newest at the bottom. Raw outputs in `align/results/`, scripts named `align/expNN_*.py`.

Slide figures (`align/figs.py`): `results/fig_loop.png` (loop convergence, exp04), `results/fig_twin_scores.png` (eval01), `results/exp07_a1_landscape.png` (metric bias), `results/exp00_look.png` (starting Ronchigrams).

## Dec 12: dry run, blind search on a flatness metric

Script `dryrun/ronch_baseline.py`, scores `dryrun/baseline_scores.json`, write-up `dryrun/summary.md`.

Metric: mean squared image gradient inside a disc over the squared mean intensity. Powell's method on all knobs, disc grown 10, 20, 30 mrad by aberration order, then a polish pass.

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Score (start 0) | 90 | 74 | 44 | 95 | 41 | 81 | 31 | 0 |
| Acquisitions | 2011 | 2007 | 1927 | 1917 | 1934 | 1930 | 1922 | 1711 |

Median 59, 3 of 8 aligned, about 2 min per seed. Coordinate descent on a full disc scored 0. Over the challenge budget by more than 10 times: 150 acquisitions per corrector episode.

## Dec 14: challenge posted, setup

- Organizer baseline at TEM-view `54f8bba`, seeds 1-10: TEM 93.6, corrector 0, leaderboard 46.8. Matches their README.
- Sealed episode: 0.41 s per acquisition, no noise (a repeat image is identical), `analyze()` has nothing for Ronchigram mode and still costs budget.
- `align/ronchsim.py`, a numpy copy of the twin's Ronchigram: correlation 1.0 and intensity ratio 1.000 against the twin on seeds 1 and 2 (`align/exp_val_sim.py`). 0.4 s per image.
- Leak found and set aside: the twin uses the same film (seed 99) in every episode and ignores the stage. Rules in `align/NOTES.md`. Everything below uses random films.

## Tolerances

Phase of π/4 at 30 mrad from one term alone (λ = 2.508 pm at 200 kV):

| Term | Starting range | Tolerance | Reduction needed |
|---|---|---|---|
| C1 | 2–40 nm | 0.70 nm | up to 57× |
| A1 | 8–118 nm | 0.70 nm | up to 170× |
| B2 | 120–2520 nm | 11.6 nm | up to 220× |
| A2 | 120–2520 nm | 34.8 nm | up to 72× |
| C3 | 6–60 µm | 1.55 µm | up to 39× |
| A3 | 0–15 µm | 1.55 µm | up to 10× |

No one-shot measurement gets 220×, so the method has to be closed-loop.

## Dec 14: what a starting Ronchigram looks like (exp00)

`align/results/exp00_look.png`: random draws from the published ranges, scaled by 1 down to 0. At full size the speckle is streaks a few pixels wide, resolvable across the disc. From about 0.03 of full size the center goes smooth and the speckle disappears.

## Dec 14: two-image fit, one shot (exp01)

Geometric optics: detector angle θ sees specimen point x = ∇W(θ). After a known defocus step d the same point shows at θ′, so ∇W(θ) − ∇W(θ′) = d·θ′. W is linear in the ten coefficients, so the matched points give linear least squares. Matching: phase correlation of 32 px patches on a 12 px grid, 222 points inside 0.85 of the aperture.

Error of each fitted term, |fit − true| / |true|, one random draw per scale (`exp01_summary.txt`):

| Size | Step d | C1 | A1 | B2 | A2 | C3 | A3 |
|---|---|---|---|---|---|---|---|
| full | 1 nm | 3% | 19% | 18% | 4% | 79% | 740% |
| full | 3 nm | 9% | 12% | 9% | 4% | 18% | 460% |
| full | 10 nm | 19% | 30% | 42% | 17% | 24% | 1432% |
| 0.3 | 3 nm | 34% | 4% | 16% | 12% | 32% | 17% |
| 0.1 | 3 nm | 329% | 78% | 19% | 116% | 47% | 111% |

Sign convention confirmed (the flipped sign gives the exact negative). At full size, one pair of images measures C1, A1, B2 and A2 to about 4–12%, enough for a first correction. A3 is not measurable from one pair. Below 0.1 of full size the fit breaks down.

## Dec 14: measuring at a large known defocus (exp02)

Idea: add a known defocus D so the speckle stays in the geometric regime, then subtract D. Different random draw (`exp02_summary.txt`):

| Size | D | d | C1 | A1 | B2 | A2 | C3 | A3 |
|---|---|---|---|---|---|---|---|---|
| full | 0 | 5 nm | 159% | 58% | 2% | 80% | 16% | 54% |
| full | 50 nm | 5 nm | 89% | 12% | 3% | 161% | 12% | 41% |
| 0.1 | 0 | 2 nm | 228% | 3% | 104% | 57% | 79% | 47% |
| 0.1 | 50 nm | 2 nm | 152% | 34% | 96% | 48% | 163% | 35% |
| 0.01 | 0 | 2 nm | 800% | 70% | 116% | 74% | 1064% | 1212% |
| 0.01 | 50 nm | 2 nm | 133% | 168% | 148% | 126% | 4082% | 12243% |

No clear gain from D. On this draw B2 is measured to 2–3% at full size but C1 and A2 are not, so accuracy depends a lot on the draw. Near alignment (0.01) every term is wrong by more than 100%.

## Decision, Dec 14

Option A first: make the two-image fit robust (multi-scale matching, outlier rejection, several defocus steps). Then option C: spend the rest of the budget on a local search of the flatness metric from the measured start. A CNN for the fine stage (option B) only if A plus C plateaus below about 75 on the corrector.

## Dec 14: robust fit, sweep over settings (exp03)

Changes: Huber reweighting of the least squares (`fit_robust`), and two matching settings: 32 px patches at 10× subpixel or 48 px patches at 50×. Median over 3 random draws per row (`exp03.txt` has all 48 rows). Best rows per size:

| Size | D | d | Patch, upsample | C1 | A1 | B2 | A2 | C3 | A3 |
|---|---|---|---|---|---|---|---|---|---|
| full | 60 | 5 | 32, 10× | 150% | 7% | 14% | 8% | 13% | 32% |
| full | 30 | 5 | 48, 50× | 85% | 15% | 13% | 12% | 10% | 65% |
| 0.1 | 60 | 5 | 48, 50× | 675% | 20% | 6% | 49% | 120% | 46% |
| 0.03 | 60 | 5 | 48, 50× | 1595% | 39% | 56% | 82% | 352% | 353% |
| 0.01 | 60 | 5 | 48, 50× | 4494% | 160% | 144% | 145% | 998% | 1088% |

A 5 nm step beats 15 nm everywhere. At full size the fit gets A1, B2, A2 and C3 to about 7–15%. Below 0.1 of full size it can't measure: geometric optics stops holding once the aberration phase is small, and at a large defocus the signal shrinks as d/D², about 0.1 px of shift per 10 nm of coma. C1 is always poor, partly because it trades off against C3.

## Dec 14: closed loop on simulated episodes (exp04)

Measure (D = 60 nm, d = 5 nm, 48 px patches, 50×), subtract the fit from the knobs, repeat. 10 random draws, random films, E is the scorer's phase error (π/4 units, ≤ 1 scores 100, 2.6 scores 75):

| Draw | Start | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Best score |
|---|---|---|---|---|---|---|---|
| 0 | 166.1 | 20.6 | 6.4 | 3.8 | 5.9 | 4.3 | 41 |
| 1 | 268.5 | 27.7 | 6.2 | 6.5 | 8.3 | 7.4 | 5 |
| 2 | 169.5 | 9.3 | 3.5 | 4.5 | 7.1 | 5.2 | 51 |
| 3 | 211.2 | 37.5 | 8.7 | 7.4 | 5.7 | 4.7 | 22 |
| 4 | 210.1 | 48.5 | 4.3 | 6.7 | 6.0 | 7.1 | 29 |
| 5 | 237.3 | 24.3 | 19.9 | 10.8 | 13.3 | 11.7 | 0 |
| 6 | 265.8 | 41.6 | 22.4 | 6.4 | 13.3 | 13.1 | 4 |
| 7 | 222.1 | 44.0 | 21.3 | 11.5 | 6.0 | 6.7 | 6 |
| 8 | 311.3 | 28.6 | 18.1 | 5.9 | 2.7 | 3.9 | 72 |
| 9 | 127.1 | 42.8 | 2.7 | 6.5 | 9.4 | 10.1 | 71 |

Two images per round. In 3–4 rounds (6–8 images) E falls 20–100×, from 127–311 to about 3–10, then wanders. After round 6 the residual is mostly C1 (2–17 units), C3 (1.6–4.3) and A1 (0.6–3.7); B2, A2 and A3 are near or under 1 on most draws. The hard, high-order terms are done by the fit; what's left are the low-order terms an operator tunes on the flat center.

## Dec 14: polish on C1, A1 and C3 (exp05, exp06)

Four rounds of the loop (8 images), then Powell on the flatness metric over C1, A1x, A1y, C3, steps scaled to each term's tolerance, 100 images.

| Draw | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| After loop | 7 | 0 | 2 | 8 | 7 | 0 | 0 | 6 | 72 | 0 | 10.2 |
| One-stage polish (exp05) | 12 | 10 | 18 | 45 | 45 | 36 | 25 | 2 | 3 | 87 | 28.3 |
| Staged polish (exp06) | 11 | 1 | 79 | 92 | 42 | 44 | 5 | 4 | 5 | 83 | 36.6 |

Staged: C1 and A1 on a 15 mrad disc (40% of the budget), C1 and C3 on 30 mrad (30%), all four on 30 mrad (30%). The polish fixes C1 and C3 well (C3 under 1 on every draw) but A1 stays at 1.5–4 units on half the draws, and on draw 8 it made things worse (72 to 5).

## Dec 14: why the polish can't finish A1 (exp07)

Draw 8 after the loop, metric over a grid of A1 knob changes (`exp07_a1_landscape.png`). The metric minimum sits 13–40 Å from the true A1 zero, further for bigger discs: E at the metric minimum is 3.2 (10 mrad disc), 4.6, 5.2 and 6.9 (30 mrad), while the true best A1 gives E = 1.3. With coma and three-fold residuals left, the flattest centered disc is not the smallest phase error. A blind flatness search has a floor set by the other residuals.

## Dec 14: first score on the twin (eval01)

`align/submission.py`, built by `align/build_submission.py` from `measure.py`, `polish.py`, the organizers' TEM baseline and `submit_main.py`. Corrector: 4 rounds of the loop (8 images), staged polish with the rest (141). Organizers' `evaluate.py`, seeds 1-10, TEM-view `54f8bba`:

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Score | 91 | 80 | 70 | 87 | 90 | 84 | 81 | 85 | 75 | 75 |
| Images used | 148 | 148 | 148 | 148 | 148 | 148 | 148 | 148 | 146 | 148 |
| Seconds | 44.4 | 38.6 | 29.8 | 28.8 | 28.8 | 28.9 | 28.7 | 28.8 | 28.6 | 28.7 |

Corrector mean 81.8, 9 of 10 aligned (organizer baseline: 0). With the baseline's TEM score of 93.6 the leaderboard number would be about 87.7. The dry-run search needed about 1,900 images per seed for a median of 59.

## Dec 14: why the twin scores higher than simulation (exp08, exp09)

| Same 10 simulated draws, staged polish | Mean score | Aligned |
|---|---|---|
| Random films, polish budget 100 (exp06) | 36.6 | 3 of 10 |
| Random films, polish budget 141 (exp08) | 40.1 | 3 of 10 |
| Twin's fixed film, budget 141 (exp09, diagnostic only) | 76.5 | 6 of 10 |

The budget isn't the reason. Through the twin's film the loop alone ends at E 2.2–7.1 instead of 2.7–13.3, and the polish finishes from there. The method never sees or uses the film; this is a diagnostic. Reading: the leaderboard uses the same film, so twin scores should hold on the secret seeds, but on an unknown specimen the method today is closer to 40. Improving the fine stage on random films is the honest target.

## Dec 14: decisions before Valency

Snapshot: git tag `pre-valency`. Everything above this line was done without Valency: the method came from first-principles optics and the dry-run lessons. Corrector numbers at this point: twin seeds 1-10 mean 81.8 (9 of 10 aligned); random-film simulation about 40.

- Goal set: the method has to work on real specimens on a real instrument, not just the twin. The random-film score is the number that stands in for real samples; the twin score is what the leaderboard sees.
- Option B (a CNN trained on simulated Ronchigrams) dropped. It learns the simulator, so it would carry the twin's blind spots (no noise, no drift, ideal detector, one film) into the real instrument, and it's hard to explain.
- Next: use Valency to find how real correctors measure aberrations and public real Ronchigram data. Queries and what came of them go in `align/VALENCY.md`, so the report can show before and after.
- Realism checks still to do in simulation: shot noise, drift between images, detector scale and rotation, knob gain and cross-talk, source-size blur, specimens with particles.

## After Valency

Literature and what it changed: `align/VALENCY.md`. Real data candidates: `align/DATA.md`.

- Dec 14: six Valency searches (6 billed calls). Our coarse stage turns out to have prior art (Akima & Yoshida 2014, a through-focus series for large low-order aberrations), which we cite. Valency also pointed to fine-stage methods for exactly where our fit fails: segment autocorrelation (Sawada et al. 2008), local Ronchigram CTF (Lupini et al. 2010), and Bayesian optimization proven on real instruments (BEACON 2024, emittance minimization 2025).
- Real data: four open Zenodo records (found by web search), from 15 MB to 9.2 GB, including defocused 4D-STEM on carbon and BEACON's aberration stacks.

## Dec 14: Sawada fine stage, one measurement (exp11)

Idea from Sawada et al. 2008 (found by Valency). Near detector angle θ the shadow image is the specimen stretched by the Hessian H(θ) of the aberration function, so the autocorrelation peak of a 48 px segment is exp(−rᵀHHr/2s²), with s the specimen's correlation length. Per segment: quadratic fit to the log of the autocorrelation peak gives HH/s², its matrix square root gives H/s, which is linear in the ten coefficients. Two images at known defoci +D and −D cancel the unknown s and separate C1 from D. Code `align/sawada.py`. No image-to-image matching, no knowledge of the specimen beyond it being statistically isotropic.

Same 10 random draws and films as exp04–exp08, after the 4-round loop. One ±D pair (2 images), correction applied once:

| Draw | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Mean E |
|---|---|---|---|---|---|---|---|---|---|---|---|
| After loop | 5.9 | 8.3 | 7.1 | 5.7 | 6.0 | 13.3 | 13.3 | 6.0 | 2.7 | 9.4 | 7.8 |
| D = 30 nm | 3.5 | 3.8 | 2.3 | 3.6 | 2.0 | 5.9 | 6.8 | 2.3 | 2.7 | 5.4 | 3.8 |
| D = 60 nm | 2.3 | 2.5 | 3.0 | 1.9 | 2.6 | 5.3 | 3.2 | 2.5 | 2.4 | 3.3 | 2.9 |
| D = 100 nm | 4.1 | 4.2 | 4.2 | 4.3 | 4.0 | 4.2 | 3.0 | 4.0 | 4.1 | 3.2 | 3.9 |

Two images remove about 60% of what the loop leaves. At 30 nm C1 is consistently half corrected (the fitted s moves with D: 0.71 Å at 30 nm, 0.87 at 60, 0.93 at 100). At 100 nm C1 and C3 come out well but B2 gets worse (2–4 units).

## Dec 14: Sawada rounds (exp12)

Same start, Sawada pairs repeated with the twin's remaining budget (20 rounds, 40 images):

| Setting | Median E, rounds 0 / 1 / 2 / 20 | Mean score | Aligned |
|---|---|---|---|
| D = 60, full gain | 6.5 / 2.5 / 2.7 / 2.9 | 67.0 | 3 of 10 |
| D = 100, full gain | 6.5 / 4.1 / 4.3 / 4.2 | 29.1 | 0 of 10 |
| D alternating 60, 100, gain 0.6 | 6.5 / 4.0 / 3.0 / 3.4 | 49.9 | 1 of 10 |
| D cycling 40–100, gain 0.5 | 6.5 / 4.5 / 3.0 / 2.8 | 67.2 | 3 of 10 |

Compared with the staged flatness polish on the same draws (36.6 at 100 images, 40.1 at 141), Sawada gets to 67 with 2–6 images. But repeated rounds at one D freeze at a fixed point (draw by draw E stops changing): the floor is a bias, not noise. The simulation is noise-free, so the likely source is the specimen's own texture under each segment, which isn't isotropic over a 48 px window. Each D looks at a different region of the film, which is why cycling D helps a little.

## Dec 14: Sawada averaged over many defoci (exp13)

Each round takes K pairs (±D) at different D and applies the median correction; rounds repeat until the 141 images run out. Same draws and films:

| Defoci per round | Rounds | Scores, draws 0–9 | Mean | Aligned |
|---|---|---|---|---|
| 5: 50–90 nm | 14 | 87 40 99 60 77 90 47 98 72 91 | 76.1 | 6 of 10 |
| 10: 50–95 nm | 7 | 80 53 99 64 73 87 35 89 68 86 | 73.4 | 5 of 10 |
| 10: 40–130 nm | 7 | 78 68 95 73 88 80 59 100 75 90 | **80.6** | 6 of 10 |
| 23: 50–116 nm | 3 | 92 59 94 76 75 71 36 98 73 87 | 76.1 | 5 of 10 |

Pre-Valency method on the same draws: 40.1 (staged flatness polish, 141 images). The spread of D matters more than the count: 10 defoci over 40–130 nm beat 23 over 50–116. Still a floor: rounds freeze after 2–3, leftovers mostly B2 and A2 (0.8–2 units) and C1 on draws 1, 6 and 8.

What sets the floor (`scratch/saw_bias.py`): at exactly zero aberration one ±D pair reads 0.5–1.5 tolerance units per component, different for every film and D, with gain close to 1 at 0.03 of full size. Averaging over defoci shrinks it but not as 1/√K.

Footprint-matched segments (`align/sawada2.py`): a segment at θ in the image at D₁ and one at θ·D₁/D₂ at D₂ see the same patch of film, so the difference of their log autocorrelation tensors should cancel the film's own texture. It doesn't: zero-aberration readings are about as large (±60 nm: C1, A1 0.1–1.9 units). The reason is physics, not texture. At 60 nm, √(λD) = 3.9 Å while the film's correlation length is 0.75 Å, so each Ronchigram is an in-line hologram, not a geometric shadow. The speckle pattern changes with D (contrast flips between +D and −D) instead of scaling, which also explains why the fitted s drifts with D in exp11. That points to Lupini et al. 2010: each segment's power spectrum carries Thon rings at uᵀH⁻¹u = n/λ, which give the local Hessian in absolute units with no specimen length.

## Dec 14: twin score with the Sawada fine stage (eval02)

`align/submission.py` rebuilt: 4 rounds of the two-image loop (8 images), then Sawada rounds of 10 ±D pairs (D = 40, 50, …, 130 nm) with the median correction, 7 rounds (140 images). Flatness polish dropped. Organizers' `evaluate.py`, seeds 1-10, TEM-view `54f8bba`:

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Score | 92 | 90 | 91 | 91 | 91 | 92 | 91 | 90 | 90 | 91 |
| Images used | 148 | 148 | 148 | 148 | 148 | 148 | 148 | 148 | 148 | 148 |
| Seconds | 23.1 | 23.0 | 53.0 | 30.0 | 37.5 | 111.1 | 115.1 | 111.9 | 93.5 | 31.9 |

Corrector mean **90.9, 10 of 10 aligned** (eval01 with the flatness polish: 81.8, 9 of 10). With the baseline's TEM 93.6 the leaderboard number would be about 92.3. The slow seeds ran while other experiments had the CPU; the limit is 300 s per episode.

## Dec 14: Sawada on the Bertoni labeled set (exp14)

100 labeled Ronchigrams from Bertoni et al.'s own simulator (300 kV, ±40 mrad on 1024 px, C1 −2.2 to −1.8 µm), one image each. One image can't fix the specimen scale, so the fit gives each term as a ratio to C1, and the labeled C1 sets the scale (the defocus an operator dials in). 128 px segments on a 32 px grid. Their network's predictions (`pred_redux`) for comparison:

| Term | True rms | Our rms error | Correlation with truth | Network rms error |
|---|---|---|---|---|
| A1x, A1y (nm) | 53, 58 | 60, 68 | 0.15, 0.01 | 0.66, 0.69 |
| B2x, B2y (nm) | 202, 192 | 211, 190 | 0.00, 0.14 | 17, 16 |
| A2x, A2y (nm) | 546, 551 | 534, 548 | 0.21, 0.14 | 36, 34 |
| C3 (µm) | 56 | 44 | 0.91 (slope 0.22) | 3.6 |

Sawada doesn't transfer to this set. Only C3, the radial change in speckle size, comes through, and at a fifth of its size. The speckle is about 10 px, its power spectrum stops just inside where the first Thon ring would be, and at 2 µm √(λD) ≈ 20 Å is larger than the film's features (≈ 15 Å), so the speckle size isn't the geometric local magnification. The network was trained on this same simulator, so its numbers are an in-distribution ceiling, not a bar for a physics method. A fair test of our stage needs ±D pairs, which a one-image set can't give.

## Dec 14: local Ronchigram CTF after Lupini 2010 (exp15, partial)

At large defocus each Ronchigram segment is an in-line hologram of the film seen through the local Hessian H of W, so its power spectrum has Thon rings sin²(πλ uᵀH⁻¹u), u in 1/rad. In the twin the ring minima sit right on √(nD/λ) at 300 nm, show only the first ring at 150 nm, and none at 60 nm (`results/exp15_thon_rings.png`). Code `align/lupini.py`: per-segment fits (`fit`) and one global fit of the ten coefficients over all segments (`fit_global`). Error per component in tolerance units, rms over 10 films (`align/exp15_lupini_bias.py`):

| Pair | At zero: C1, A1x, A1y, B2x, B2y | At 0.03 of full size: same terms |
|---|---|---|
| ±150 nm, global fit | 0.44 0.71 0.31 0.21 0.25 | 1.26 2.38 2.02 2.29 2.52 |
| ±300 nm, global fit | 3.04 8.03 2.38 0.48 0.44 | 2.98 7.59 1.48 1.11 0.87 |

Good at exactly zero, worse than Sawada once small aberrations are present: on several draws the fit stays at its start for B2 or A1 (error equal and opposite to the truth), and +D and −D images read C1 with opposite errors (+0.75 and −1.0 units against a true 0.96). Per-segment fits are off by about 7% at 150 nm (100 Å rms on the diagonal). The twin's film has almost no power past 0.3 Å⁻¹, so only one to four rings are usable. Not pursued further tonight. Real amorphous carbon has a much broader spectrum, so this may do better on the Weizmann frames than in the twin.

## Dec 14: Sawada with pooled estimates (exp16)

Every pair at its own defocus (70 values over 40–130 nm, 10 per round spread over the whole range). Each pair measures the offset ĥ = c − knob, and since the knob is known exactly, the median of ĥ over rounds 2–7 is a final estimate that uses 60 pairs instead of the last 10.

| Final step | Scores, draws 0–9 | Mean | Aligned |
|---|---|---|---|
| Last round's median (like exp13, new defoci each round) | 82 65 93 61 89 70 53 100 72 85 | 77.0 | 5 of 10 |
| Pooled median over rounds 2–7 | 84 65 97 76 87 78 54 100 76 90 | 80.7 | 8 of 10 |
| exp13, same 10 defoci every round | 78 68 95 73 88 80 59 100 75 90 | 80.6 | 6 of 10 |

Pooling helps the aligned count, not the mean. Draws 1 and 6 stay near E 3 whatever the defoci, so most of the leftover bias belongs to the film, not to the choice of D. Submission unchanged.

## Dec 14: frozen pre-Valency code (before_valency/)

`before_valency/align/` is the `align/` folder exactly as at tag `pre-valency`, also on branch `before-valency`, so the Claude-only method can be rerun next to the current one. Rerun of its submission on twin seeds 1-10 today: **81.8, 9 of 10 aligned**, the same per-seed scores as eval01 (`before_valency/rerun_twin.txt`).

## Dec 14: the twin can't show more rings; Lupini in a bigger box (exp17)

The twin's probe lives on a 512 grid at 0.193 Å, a 99 Å periodic box. A probe defocused past about 110 nm is wider than that (diameter 2·D·45 mrad) and wraps, so the Ronchigram repeats every 99 Å / D in angle (`align/exp17a_wrap_check.py`):

| D | Predicted repeat | Best shift found | Correlation |
|---|---|---|---|
| 300 nm | 86.7 px | 87 px | 0.95 |
| 150 nm | 173 px | outside the test range | |

So "more rings" by more defocus is a lattice artifact in the twin, which explains the 8-unit A1x errors at ±300 nm in exp15 (along the box axes). Logged in `align/NOTES.md` as a twin limit for the audit.

Same test as exp15, in `ronchsim` with a 2048 grid (395 Å box, no wrap up to about 440 nm), same film model and optics. 96 px segments at 300 and 400 nm, 64 px at 150 nm. One ±D pair, global fit, rms error per component in tolerance units over 10 films:

| Pair | Size | C1 | A1x | A1y | B2x | B2y | A2x | A2y | C3 |
|---|---|---|---|---|---|---|---|---|---|
| ±150 nm | 0 | 0.44 | 0.46 | 0.43 | 0.35 | 0.40 | 0.13 | 0.27 | 0.13 |
| ±300 nm | 0 | 0.43 | 0.34 | 0.16 | 0.16 | 0.37 | 0.17 | 0.12 | 0.11 |
| ±400 nm | 0 | 0.21 | 0.33 | 0.34 | 0.19 | 0.21 | 0.18 | 0.16 | 0.07 |
| ±150 nm | 0.03 | 1.18 | 1.31 | 1.89 | 2.21 | 2.82 | 0.71 | 0.90 | 0.85 |
| ±300 nm | 0.03 | 0.60 | 0.39 | 0.36 | 0.21 | 0.27 | 0.16 | 0.13 | 0.10 |
| ±400 nm | 0.03 | 0.42 | 0.41 | 0.38 | 0.37 | 0.48 | 0.21 | 0.18 | 0.17 |

With enough rings (about 6–9 at 300–400 nm) one pair of images measures every term to under 0.6 units, with or without small aberrations present. A Sawada pair reads 0.5–1.5 units even at zero (exp13 notes). At 150 nm, with 2–3 rings, the fit still loses track. On a real instrument the field of view isn't a 99 Å box and carbon has more high-frequency power than the twin's film, so this is the regime a real specimen would be in.

## Dec 14: full loop in the 2048-grid sim, Lupini vs Sawada (exp18)

`ronchsim` on a 2048 grid (395 Å box, no probe wrap), random films, same 10 draws. 4 rounds of the two-image fit (8 images), then either Lupini rounds (one ±D pair per round, D cycling 300/350/400 nm, 6 rounds, 12 images) or Sawada rounds as in the submission (10 pairs over 40–130 nm, 7 rounds, 140 images):

| Fine stage | Images after the loop | Scores, draws 0–9 | Mean | Aligned |
|---|---|---|---|---|
| Lupini, global ring fit | 12 | 100 100 99 100 97 99 100 98 100 99 | **99.2** | 10 of 10 |
| Sawada, median of 10 pairs | 140 | 59 74 35 45 55 56 31 81 67 63 | 56.6 | 1 of 10 |

Lupini's E after round 1 is 0.7–2.1 on every draw and then stays at 0.5–1.9. Every term ends under 0.75 units. Sawada freezes after round 2 at E 2.4–4.3, mostly B2 (0.9–2.8 units) and C1. Sawada did better in the 512 grid (80.6, exp13), so some of that score came from the twin's 99 Å box. Its two largest defoci (120 and 130 nm) wrap, and a periodic film has less texture noise to average. Lupini needs defocus the twin can't simulate, so the twin submission keeps Sawada, and Lupini is the method for a real instrument. Noise, drift and detector effects are still absent from this simulation (open idea 2).

## Dec 14: real Ronchigrams from Weizmann 17041454 (exp19)

Details and metadata in `align/DATA.md`. Defocused probe on a double carbon foil with gold, 200 kV, 200 × 200 scan at 0.706 nm, 256 × 256 frames at about 5 counts per pixel. After 3 px smoothing the speckle tracks the probe as a shadow image:

| Probe moved by | Shadow shift (row, col) px | Correlation after shift |
|---|---|---|
| 1 step in x | 16.7, 0.8 | 0.54 |
| 2 steps in x | 33.2, 2.6 | 0.34 |
| 3 steps in x | 49.0, 3.0 | 0.44 |
| 1 step in y | 2.2, −15.6 | 0.50 |
| 2 steps in y | 0.8, −31.0 | 0.34 |

Summed spectra over 900 frames show no Thon rings at this dose. Probe-shift local magnification is directly measurable on real data; ring fitting isn't, without summing many more frames.

## Dec 14: dose sweep with shot noise, Lupini vs Sawada (exp20)

exp18 loop on the 2048 grid with Poisson noise on every image, coarse stage included. Dose n = mean counts per detector pixel inside the aperture (44,136 pixels), image = Poisson(n I) / n. Same 10 random-film draws.

| Fine stage | Dose (counts/px) | Images | Total electrons | Mean score | Aligned |
|---|---|---|---|---|---|
| Lupini | noiseless | 20 | | 99.2 | 10 of 10 |
| Lupini | 1000 | 20 | 8.8e8 | 99.3 | 10 of 10 |
| Lupini | 100 | 20 | 8.8e7 | 99.4 | 10 of 10 |
| Lupini | 20 | 20 | 1.8e7 | 97.9 | 10 of 10 |
| Lupini | 5 | 20 | 4.4e6 | 96.5 | 10 of 10 |
| Sawada | noiseless | 148 | | 56.6 | 1 of 10 |
| Sawada | 1000 | 148 | 6.5e9 | 56.2 | 2 of 10 |
| Sawada | 100 | 148 | 6.5e8 | 56.5 | 1 of 10 |
| Sawada | 20 | 148 | 1.3e8 | 55.7 | 2 of 10 |
| Sawada | 5 | 148 | 3.3e7 | 65.4 | 3 of 10 |

Sawada's score doesn't drop with dose. At 5 counts/px it is even a bit higher (65.4), maybe noise breaking up the film texture its bias comes from; not checked, one set of draws. Its final E doesn't move with dose: the limit is its bias (speckle read as a geometric shadow), not noise, and it freezes after round 2 as in exp18.

At 5 counts/px, the Weizmann dose, Lupini still aligns every draw, but E bounces between rounds (draw 7: 2.6, 3.3, 2.6, 3.0, 3.9, 1.6), so a pass can depend on which round it stops at. Noise hurts the coarse stage more: E after it is 9–21 at 5 counts/px vs 4.5–12 noiseless, and Lupini still recovers in one round. No partial coherence, source size, detector blur or drift yet, so these are upper bounds.

## Dec 14: per-segment Lupini vs joint fit under shot noise (exp21)

exp20 Lupini loop with only the fine-stage fit swapped: `L.fit` (per-segment ring fit, then robust least squares, Lupini 2010 as published) against `L.fit_global` (all segments of both images in one Powell fit). Same draws, films, noise seeds, coarse stage, 20 images. Run in a fresh Python 3.12 `.venv` (numpy, scipy, scikit-image only; `vendor/` not in this clone).

| Fit | Dose (counts/px) | Mean score | Aligned | Final E range |
|---|---|---|---|---|
| Per-segment | 100 | 99.2 | 10 of 10 | 0.5–1.6 |
| Joint | 100 | 99.1 | 10 of 10 | 0.5–1.7 |
| Per-segment | 20 | 97.6 | 10 of 10 | 0.6–2.2 |
| Joint | 20 | 97.1 | 10 of 10 | 0.7–1.9 |
| Per-segment | 5 | 94.4 | 10 of 10 | 1.1–2.0 |
| Joint | 5 | 91.8 | 10 of 10 | 1.0–2.3 |

The joint fit has no low-dose advantage. Per-segment is level at 100 and 20 counts/px and 2.6 points ahead at 5. The joint fit is also less steady between rounds at 5 counts/px: E jumps to 6.2 (draw 5, round 5) and 4.2 (draw 1), against a worst of 3.4 for per-segment. The robust reweighting in `L.fit` throws out bad segments, and the joint fit has no such step.

The joint fit here does not reproduce exp20 on the same seeds: 99.1 / 97.1 / 91.8 vs 99.4 / 97.9 / 96.5 at 100 / 20 / 5. The code path is the same, so the likely cause is the environment (new numpy/scipy, Python 3.12.16), through the film or Powell's path. The comparison inside exp21 is paired and stands; exp20's absolute numbers need a rerun in this environment before they go on a slide.

## Dec 15: exp20 Lupini rerun in the new environment

`exp20_dose.py lupini` in the `.venv`: 99.2 / 99.3 / 99.1 / 97.1 / 91.8 at noiseless / 1000 / 100 / 20 / 5 counts/px, 10 of 10 each. Matches exp21's global arm draw for draw, so the exp21 gap was the environment. These replace the exp20 Lupini numbers for slides. `results/exp20_rerun.txt`.

## Dec 15: calibrated stopping from the per-segment fit covariance (exp22)

Per-segment Lupini loop at 5 counts/px, 100 random-film draws (seeds 2000-2099), 6 fine rounds at 300 / 350 / 400 / 300 / 350 / 400 nm. After each round, posterior of the residual = N(0, k^2 cov), cov from the reweighted least squares; P(E <= 2.6) from 300 draws. Stop at the first round with P >= 0.95. k picked on draws 0-49, judged on 50-99. `exp22_stop.py`, `exp22_coverage.py`.

| k | Confident rounds | Aligned when confident | Images at stop | Aligned at stop |
|---|---|---|---|---|
| 1 (raw) | 1.00 | 0.76 | 10 | 0.62 |
| 2 (train) | 0.33 | 0.96 | 14 | 0.96 |
| 2 (test) | 0.33 | 0.98 | 14 | 0.96 |
| 3-8 | 0 | | 20 | 0.96 |
| fixed 6 rounds | | | 20 | 0.98 |

Raw cov is overconfident by about 2x, as expected from overlapping segments. With k = 2 the "95%" rounds are aligned 97% of the time, held-out draws included.

The error bar carries no per-episode information. Confidence is all or nothing by round: P >= 0.95 in every round at 400 nm and in none at 300 or 350 nm (median sd of C1 2.1 vs 3.0-3.4 Angstrom). The stop rule reduces to "stop after the first 400 nm pair". The truth follows the same pattern: aligned 96-98% after 400 nm rounds against 62-66% after 300 nm and 91% / 62% after 350 nm. Defocus sets both the noise and the error bar, and the draw barely matters.

Calibration by bin (k = 2, all 600 rounds): P 0.5-0.8 observed 0.68; P 0.8-0.95 observed 0.74 (overconfident); P >= 0.95 observed 0.97.

So the adaptive stop as built is a fixed schedule in disguise. The useful finding is the defocus: 400 nm rounds beat 300 and 350 nm. Next test: every round at 400 nm or larger, against the 300/350/400 cycle.

## Dec 15: every fine round at 400 nm (exp23)

exp22 with all six fine rounds at 400 nm, draws 0-49 paired with exp22. 400 nm is the largest clean defocus on the 2048 grid (probe 2 D alpha = 360 A of the 395 A box; 450 nm is 405 A and wraps).

| Schedule | Aligned after round 1..6 | Mean final score |
|---|---|---|
| 300/350/400 cycle (exp22, draws 0-49) | 0.62 0.52 0.96 0.92 0.56 0.96 | 94.1 |
| all 400 nm | 0.06 0.76 0.90 0.96 0.90 0.98 | 91.5 |

Worse. Straight out of the coarse stage (E 8-23 at 5 counts/px) a 400 nm pair aligns 6% against 62% for 300 nm. The cycle's 400 nm rounds did well in exp22 because they came after 300 and 350 nm rounds had cut the residual. Coarse to fine in defocus is the right order; schedule unchanged.

## Dec 15: partial coherence vs Thon rings (exp24)

`R.ronch_pc`: incoherent mean of 8 probes, each shifted by a Gaussian source position (sd src at the specimen) and defocused by a Gaussian energy-spread offset (sd dC1). Reproduces `R.ronch` exactly at src = dC1 = 0. One +-400 nm pair at 5 counts/px, per-segment fit, 4 random-film draws scaled to E = 8 (a post-coarse residual). Ring match = mean segment score from `L.local_H` (about 0.05 is no rings).

| Source sd (A) | dC1 sd 0 A | 25 A | 50 A |
|---|---|---|---|
| 0 | E 1.9, 4 of 4, match 0.135 | 3.9, 0 of 4, 0.121 | 4.5, 0 of 4, 0.104 |
| 2 | 5.7, 0 of 4, 0.062 | 6.4, 0 of 4, 0.059 | 8.2, 0 of 4, 0.059 |
| 5 | 6.2, 0 of 4, 0.053 | 6.2, 0 of 4, 0.051 | 9.2, 0 of 4, 0.051 |
| 10 | 5.2, 0 of 4, 0.053 | 6.7, 0 of 4, 0.051 | 6.1, 0 of 4, 0.051 |

A 2 A source already takes the rings to the noise floor, and one pair then barely moves E (8 to 5.7). At 400 nm the first ring sits at a specimen period sqrt(lam D) = 10 A, so a 2 A source damps it by exp(-2 pi^2 s^2 q^2) = 0.45 and the outer rings far more. Energy spread matters less: 25 A (a Themis X-FEG) still leaves visible rings but costs about 2 units of E per pair.

This is the likely reason exp19 saw no rings in the Weizmann frames, and it makes every Lupini number so far an upper bound for a point source. Two ways out: larger defocus (period grows as sqrt(D), so 1600 nm doubles it, but needs the 4096 grid), or a smaller effective source (higher-coherence probe, which costs current). Not yet run: src 0.5 and 1 A, more draws, more than one pair.

## Dec 15: our own TEM-half method, Thon-ring series fit (exp22, exp23, eval03)

The TEM task (`tem-focus-stig`): gold on carbon at 200 kV, hidden defocus offset (Scherzer ± 140 nm) and 15–50 nm of A1, 60 acquisitions, 120 s. Score = 100·(1 − pe/4), pe the phase error at the point resolution in π/4 units, which works out to about 100 − 4.1 × (|Δf| + |A1|) in nm. The organizers' baseline calls the twin's own `analyze("fit_ctf")`; reproduced here at 93.6 (10 of 10, 8–12 images), i.e. about 1.5 nm of combined error left.

Ours (`align/thon.py`, `align/tem_thon.py`) uses no `analyze()`. The log power spectrum is flattened (12 px Gaussian background, local RMS), then correlated with −cos(2χ + 2w) over 0.06–0.5 Å⁻¹, and the fit is joint over a defocus series: one shared df0, A1 vector and amplitude-contrast phase w, with each frame's read-back knob as an exact offset. Cs comes from the published Scherzer target, λ from `state()`. Episode: frames at knob −150 and +150 nm, wide search; correct A1; a 4-frame series at the knob end furthest from focus (±150, 130, 110, 90 nm), refit, twice; set A1 and defocus. 10 images, ~20 s.

What it took, on seed 1 and fresh draws:

| Step | Result |
|---|---|
| Fit without amplitude contrast | df0 1.0 nm too far underfocus on both good frames (true −205.1, fit −206.1) |
| Fit w as well | 0.4–0.6 nm off on single frames; w = −0.05 to −0.08 |
| Background blur 3 / 5 / 8 / 12 px | Only 12 px kept the rings of the −205 nm frame (10 px apart) |
| Frames "deeper than −150 nm" | The knob clamps at ±150 nm: all twin seeds scored 0 until the read-back value was used |
| Underfocus end only | Seed 107 (df0 = +60 nm) reaches only −90 nm, few rings, score 0; going to the overfocus end fixed it (96) |
| w unbounded | Seed 9: w = −0.5 bought a wrong basin 26 nm off; wall at \|w\| = 0.2 fixed it (97) |
| Astigmatism grid / 13 starts | Missed the basin at A1 = 42 and 49 nm (seeds 110, 115); a 12-sector defocus scan + cos 2φ fit as an extra start fixed both (96, 98) |

Honest benchmark (exp23): seeds 101–140, never 1–10, both methods on the same draw. "move" puts the stage at a random spot within ±200 nm, so the field differs; "noise" is `realistic=True`. Scores from `m.score()` offline after the run.

| Condition | Ours, mean | Baseline, mean | Ours, worst | Draws |
|---|---|---|---|---|
| Twin scene | **96.5** | 91.3 | 93 | 40 |
| Moved stage | **96.8** | 87.9 | 93 | 40 |
| Shot noise | **96.5** | 91.3 | 93 | 40 |

Over all 120 draws ours never fell below 93 and the final cost stayed between −0.33 and −0.49 (a good fit correlates 0.3–0.5 with the rings; the wrong-basin fits sat at 0.1). The baseline scored 0 on 4 draws, which is most of its lower mean. `realistic=True` gives the same score as the plain twin on every draw for both methods, so the setting does nothing to these frames and shot noise is not really tested here.
Crystalline specimens (exp23, 20 draws each, earlier version of the fit): Si 33.0 vs 0, graphene 14.7 vs 0. Neither method has Thon rings to work with there; out of scope.

Remaining error is a bias, not scatter: Δf ends +0.2 to +1.0 nm (overfocus side of target) on every seed checked, A1 under 0.2 nm. That 0.5 nm average is worth about 2 points; not found yet.

Submission (eval03): `align/submission.py` now runs `tem_thon` for the TEM task and falls back to the baseline if the final cost is above −0.25 (never triggered in exp23). Organizers' `evaluate.py`, seeds 1–10, TEM task only:

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours | 97 | 99 | 97 | 95 | 99 | 97 | 97 | 97 | 97 | 95 | **97.0**, 10 of 10 |
| Baseline | 93–94 | 93–94 | 94 | 94 | 94 | 93 | 93 | 93 | 94 | 94 | 93.6 |

Corrector code is unchanged and was not rerun here (90.9 from eval02). Leaderboard estimate (90.9 + 97.0) / 2 = 94.0, up from 92.3.

## Dec 15: merged submission, both tasks (eval04)

`main` at `b085e82`, organizers' `evaluate.py`, seeds 1-10, TEM-view `54f8bba`: TEM 97.0 (95-99), corrector 90.9 (90-92, 148 images), success 1.0 on both, leaderboard **94.0**. `results/eval04_both.txt`, `results/eval04_both.json`.

## Dec 15: torch/CUDA port of the simulator, exp20 rerun

`align/ronchsim_torch.py`: `ronch(ab, ap_mrad, phase)` with the numpy signature, and `ronch_batch(list_of_ab, ...)` for several defoci in one batched FFT. chi in float64 on the GPU (it reaches ~1e3 rad at 400 nm), FFTs in complex64. Films, chi for scoring and E stay in `ronchsim`. Set `RT.N = 2048` for the big box. `align/check_torch_sim.py`, output in `results/check_torch_sim.txt` (RTX 3070 Ti, 9800X3D):

| Case | Correlation vs numpy | Max rel err |
|---|---|---|
| N=512, twin film, seeds 1, 2 | 1.00000000 | 6–8e-7 |
| N=2048, draws 0, 1, C1 + 0 / 300 / −400 nm | 1.00000000 | 7–9e-7 |
| N=2048, batch of 10 defoci | 1.00000000 (min) | |

| Grid | numpy per image | torch per image | torch batched (10) |
|---|---|---|---|
| 512 | 80 ms | 0.88 ms | |
| 2048 | 1225 ms | 10.7 ms | 10.1 ms |

The first version took ~100 ms a call at either size. The profiler put 95% of it in `aten::copy_`: `torch.as_tensor(float64 film, dtype=float32, device=cuda)` converts on the CPU. Converting in numpy and keeping the film on the GPU (cached by identity) removed it.

exp20 rerun with the torch sim (`exp20_dose.py lupini,sawada torch`, `results/exp20_torch.txt`), 88 min wall with 11 workers sharing the GPU, now bound by the CPU fits:

| Fine stage | Dose | exp20 (old env, numpy) | exp21 joint fit (new env, numpy) | Torch rerun | Aligned |
|---|---|---|---|---|---|
| Lupini | noiseless | 99.2 | | 99.2 | 10 |
| Lupini | 1000 | 99.3 | | 99.4 | 10 |
| Lupini | 100 | 99.4 | 99.1 | 98.9 | 10 |
| Lupini | 20 | 97.9 | 97.1 | 97.4 | 10 |
| Lupini | 5 | 96.5 | 91.8 | 88.4 | 8 |
| Sawada | noiseless | 56.6 | | 56.6 | 1 |
| Sawada | 1000 | 56.2 | | 56.3 | 1 |
| Sawada | 100 | 56.5 | | 55.9 | 1 |
| Sawada | 20 | 55.7 | | 56.6 | 2 |
| Sawada | 5 | 65.4 | | 60.1 | 2 |

Noiseless per-draw scores are identical to exp20 for both methods, so the torch sim reproduces the numpy loop. With noise, no two of the three runs agree, though the Poisson seeds are the same: a 1e-7 change in an image flips a few counts, and Powell and the robust weights amplify that into a different path. So the exp20/exp21 gap was not an environment bug; it is the run-to-run spread of one noise realization. At 5 counts/px that spread is 88–96 with 8–10 of 10 aligned. Draws 0 and 7 missed here, ending at E 2.9 and 2.6 (just over the cut) after bouncing between 1 and 3.5 across rounds, as draw 7 did in exp20. Dose numbers need several noise seeds per draw before they go on a slide.

## Dec 15: coherence map, full loop (exp26)

exp21 loop (coarse stage, 6 per-segment Lupini rounds at 300/350/400 nm, 20 images), every image partially coherent from `RT.ronch_pc` (8 samples, GPU), random films, draws 0-11, one noise realization per draw. `RT.ronch_pc` matches `R.ronch_pc` at correlation 1.0 and takes 81 ms per 2048 image. First try batched the 8 samples in float64 (about 1 GB per process); 7 workers paged the 8 GB card to RAM and finished nothing in 44 min. One sample at a time with the phase wrapped before float32: 406 MB peak, whole map in about 8 min on 6 workers.

| Source sd (A) | Energy-spread sd (A) | Dose (counts/px) | Mean score | Aligned of 12 | Median final E |
|---|---|---|---|---|---|
| 0 | 0 | 5 | 96.2 | 12 | 1.3 |
| 0 | 25 | 5 | 69.3 | 6 | 2.7 |
| 0.5 | 0 | 5 | 85.0 | 10 | 2.0 |
| 0.5 | 25 | 5 | 76.2 | 9 | 2.1 |
| 1 | 0 | 5 | 28.4 | 1 | 4.8 |
| 1 | 25 | 5 | 9.0 | 0 | 9.8 |
| 2 | 0 | 5 | 0.0 | 0 | 370 |
| 2 | 25 | 5 | 0.0 | 0 | 323 |
| 5 | 0 | 5 | 0.0 | 0 | 543 |
| 5 | 25 | 5 | 0.0 | 0 | 532 |
| 1 | 0 | 100 | 97.3 | 12 | 1.1 |
| 2 | 0 | 100 | 23.6 | 3 | 149 |
| 5 | 0 | 100 | 0.0 | 0 | 547 |

A cliff between 0.5 and 1 A of source size at 5 counts/px. 20x the dose moves it by about a factor of 2 (1 A recovers fully, 2 A gives 3 of 12). From 2 A up the loop doesn't just stall, it runs away: E in the hundreds, because the ring fit returns large wrong corrections and nothing rejects them. A guard (reject a correction that the next pair doesn't confirm, or a ring-contrast floor) would turn that into "can't measure, stop", which is the decision an agent layer could own. The 0 A / 25 A cell (6 of 12) below the 0.5 A / 25 A cell (9 of 12) is the noise of 12 draws with one realization each.

Figure 1: `results/fig_coherence.png` (also `video/assets/`), from `align/fig_coherence.py`.

## Dec 15: Weizmann 17041454, 48 px segment spectra (exp25)

Fresh Zenodo download, md5 dbecce549a94e250dd25966f354b68b0 (matches). `ELA_NonFiltered_DoubleLayer.prz` extracted to `data/weizmann_17041454/extract/`; frames read as a raw float32 memmap, pickles never loaded. Power spectrum of each 48 px segment (5 x 5 grid, 32 px step) summed over 900 frames (scan 85-114 in both directions). `results/exp25_wz_segments.png`.

No Thon rings in any segment. Every inner segment is a smooth, slightly anisotropic central blob falling to the noise floor; the four corner segments show only the aperture-edge streak. So the exp19 null was not an artifact of summing one large block: the rings are absent segment by segment too.

This fits the exp26 coherence map (rings and alignment gone above about 1 A source sd at this dose), but doesn't prove source size is the cause: the defocus and convergence angle of these frames are not recorded, and the probe-shift magnification (16.7 px per 0.706 nm) only fixes D once the detector's angular pixel size is known. Missing to make it a direct comparison: simulated frames at this geometry summed the same way, with and without a finite source.

## Dec 15: first runaway guard, fine stage only (exp27)

exp26 loop with two checks on the Lupini rounds: stop if the ring match q < 0.08, undo and stop if a correction is bigger than the last. Same draws and seeds as exp26.

| Source sd (A) | dC1 sd (A) | Aligned of 12 (exp26 unguarded) | Max final E | Mean score |
|---|---|---|---|---|
| 0 | 0 | 10 (12) | 3.0 | 91.1 |
| 0.5 | 0 | 1 (10) | 97 | 7.9 |
| 1 | 0 | 0 (1) | 181 | 0 |
| 2 | 0 | 0 (0) | 504 | 0 |
| 5 | 0 | 0 (0) | 663 | 0 |
| 0 | 25 | 4 (6) | 181 | 35.8 |
| 0.5 | 25 | 0 (9) | 221 | 3.8 |
| 1 | 25 | 0 (0) | 347 | 0 |

Too strict: it never made a run worse than the coarse stage left it, but it cost most of the 0.5 A alignments (10 of 12 down to 1). The floor of 0.08 sits above q for usable pairs that start far out (0.5 A, E 52 after the coarse stage: q 0.04-0.07 in round 1, then rising as the loop converges).

The bigger finding is where the runaway happens. E after the coarse stage alone, exp26 data: median 14.5 / 52 / 127 / 362 / 546 at source sd 0 / 0.5 / 1 / 2 / 5 A. The coarse shadow-shift fit diverges first; the Lupini rounds then rescue what they can (52 to 2.0 at 0.5 A; 95 to 1.1 at 1 A with 100 counts/px). The cliff in exp26 is mostly the coarse stage, with ring fading (exp24) on top. Rejected; replaced by exp29 (guards on both stages, floor at the no-ring level 0.05).

## Dec 15: instrument and safety layers, guarded loop (exp29)

`align/scope.py`: `SimScope` (GPU sim, coherence, Poisson noise; truth_E for scoring only), `RealScope` stub (ronchigram, apply, state), `SafeScope` (per-step clamp, total limit, exact undo, dry run). `align/align_loop.py`: the loop written only against that layer. Hackathon site and MLM3_Challenges read Dec 15: no real instrument is offered, twins only.

Aligned of 12 / runs ending worse than the start / median final E, same draws as exp26 (unguarded):

| Source sd, spread | v1 (undo on any growth) | v2 (coarse revert unless it halves; fine undo only if > 2x) | exp26 unguarded |
|---|---|---|---|
| 0, 0 | 9 / 0 / 1.7 | 8 / 0 / 1.9 | 12 / 1.3 |
| 0.5 A, 0 | 5 / 0 / 2.9 | 1 / 0 / 179 | 10 / 2.0 |
| 1 A, 0 | 0 / 2 / 145 | 0 / 1 / 204 | 1 / 4.8 |
| 2 A, 0 | 0 / 6 / 221 | 0 / 0 / 211 | 0 / 370 |
| 5 A, 0 | 0 / 7 / 307 | 0 / 0 / 211 | 0 / 543 |
| 0, 25 A | | 3 / 0 / 194 | 6 / 2.7 |
| 0.5 A, 25 A | | 2 / 1 / 179 | 9 / 2.1 |

v2 is safe where the method can't work (2 and 5 A: no run ends worse than it started, against 6-7 of 12 for v1 and E 370-543 unguarded), but its coarse revert also fires on runs the Lupini rounds would have rescued (0.5 A: 10 of 12 unguarded, 1 guarded). The coarse stage's own correction size doesn't separate "slow but recoverable" from "diverging". Open: decide the revert from ring contrast after the coarse stage instead (rings visible means Lupini can take over), or hand that one decision to the agent layer.

## Dec 15: guard v3, decided by the Thon rings (exp29 v3)

v1 and v2 judged the coarse stage by its own correction sizes and failed both ways (table above). v3 measures the ring match q of one 300 nm pair at the start (q0) and after the coarse stage (q1, which is fine round 1), and reverts the coarse stage if q1 <= q0 + 0.01: rings only sharpen as the column comes in. Fine rounds undo a correction that more than doubles. 2 extra images. `align/align_loop.py`; v1 and v2 outputs in `results/exp29_v1.txt`, `exp29_v2.txt`.

| Source sd, spread | v3: aligned / worse than start / median E | exp26 unguarded: aligned / median E |
|---|---|---|
| 0, 0 | 12 / 0 / 1.3 | 12 / 1.3 |
| 0.5 A, 0 | 8 / 0 / 2.1 | 10 / 2.0 |
| 1 A, 0 | 0 / 1 / 179 | 1 / 4.8 |
| 2 A, 0 | 0 / 0 / 211 | 0 / 370 |
| 5 A, 0 | 0 / 1 / 211 | 0 / 543 |
| 0, 25 A | 5 / 0 / 3.1 | 6 / 2.7 |
| 0.5 A, 25 A | 7 / 0 / 2.5 | 9 / 2.1 |
| 1 A, 25 A | 1 / 2 / 168 | 0 / 9.8 |

Adopted as the guard in `align_loop.py`. Costs 2 of 10 alignments at 0.5 A and leaves 1-2 of 12 runs slightly worse than the start at 1-5 A (vs 12 of 12 far worse unguarded at 2 and 5 A). At 1 A it gives up runs that end at E 4.8 unguarded, which is not aligned either.

## Dec 15: can the coarse stage survive a finite source? (exp30)

Coarse stage only (4 rounds), 8 draws with exp26 seeds, 5 counts/px, median E after it at source sd 0 / 0.5 / 1 / 2 A:

| Variant | 0 | 0.5 A | 1 A | 2 A |
|---|---|---|---|---|
| base (60 nm, step 5 nm, 48 px patches) | 14.5 | 52 | 146 | 352 |
| low-pass sd 2 px before matching | 13.1 | 58 | 106 | 412 |
| low-pass sd 4 px | 46 | 84 | 168 | 431 |
| 96 px patches | 91 | 145 | 258 | 369 |
| step 20 nm | 96 | 90 | 143 | 299 |
| low-pass 2 px + step 20 nm | 86 | 68 | 116 | 203 |

No variant moves the cliff. The best gains (1 A: 146 to 106; 2 A: 352 to 203) still end near or above the starting E of 127-311, and the big-patch and big-step variants lose the point-source case (14.5 to 86-96). The film's speckle is near-atomic (blur 0.75 A), so a 1-2 A source removes the information itself; no matching scheme brings it back. Rejected. The remaining lever is the specimen: a film with nanometre-scale structure (gold particles, as on the Weizmann sample) keeps shadow contrast under the same blur.

## Dec 15: particle specimen (exp31)

Same carbon film plus spheres 16-50 A across, about 9% coverage, phase 0.1 rad/A of thickness (max 4.9 rad). 8 draws, exp26 seeds, 5 counts/px.

| Source sd | 0 | 0.5 A | 1 A | 2 A | 5 A |
|---|---|---|---|---|---|
| E after coarse stage, particles (carbon only, exp30 base) | 15.2 (14.5) | 55 (52) | 163 (146) | 445 (352) | 570 (546) |
| Full guarded loop, aligned of 8 | 3 | 3 | 0 | 0 | 0 |

No help to the coarse stage, and the particles cost the fine stage (point source: 3 of 8 aligned vs 12 of 12 on carbon; strong local phase breaks the weak-phase ring model). The coarse failure isn't lost fine speckle alone: shadow features of 16-50 A should survive a 1-2 A blur, yet the fit diverges the same way. Rejected. Not explored: why the coarse fit diverges under a blurred source even with coarse features (candidate: the blur changes the local magnification the shift fit assumes, a model error rather than a signal loss).

## Dec 15: agent pilot (exp28), $0.81 of API

claude-opus-5-5, effort medium, decides apply / discard / stop per fine round from q, correction size and history (never sees E). Coarse stage unguarded, as in exp26/27. 15 episodes, $0.05-0.07 each.

| Source sd | Agent: aligned / worse than coarse stage | exp26 unguarded, same draws: aligned |
|---|---|---|
| 0.5 A, draws 0-7 | 0 of 8 / 0 (draw 1: 39 to 3.8, the only run where it applied anything) | 7 of 8 (final E 1.5-3.4) |
| 2 A, draws 0-6 | 0 of 7 / 0 (applied nothing, q 0.02-0.04) | 0 of 7 (runs away) |

Safe but far too cautious, the same failure as the exp27 rule guard. At 0.5 A the first proposals are 31-37 units with q 0.06-0.11, and the agent read "big step from weak rings" as noise, while these are real corrections (the unguarded loop takes them and aligns). Its reasoning noticed the tell: proposals stayed the same size round after round with nothing applied, which noise wouldn't do. The system prompt's anchors (clean q about 0.13, big = dangerous) pushed it the wrong way. Next: tell it that repeatable proposals across rounds are real, and give it an undo so it can apply and check instead of refusing.

## Dec 15: official rerun (eval05) and agent v2 (exp28), $0.85 of API

eval05, organizers' `evaluate.py`, seeds 1-10, both tasks: TEM 97.0, corrector 90.9, 10 of 10 each, **leaderboard 94.0**. Confirms eval04.

Agent v2: system prompt gives the measured ranges (q < 0.05 no rings; q 0.06-0.11 with sizes 20-40 normal after the coarse stage) and says to judge a step by its effect, with a new undo_last tool. Same draws as the pilot plus held-out draws 8-11.

| Source sd | Agent v2 aligned | Median final E | exp26 unguarded | Guard v3 (exp29) | Agent v1 (pilot) |
|---|---|---|---|---|---|
| 0.5 A, draws 0-7 | 6 of 8 | 2.3 | 7 of 8 | | 0 of 8 |
| 0.5 A, draws 8-11 (held out) | 3 of 4 | 2.0 | 4 of 4 | | |
| 0.5 A, all 12 | 9 of 12 | 2.1 | 10 of 12, median 2.0 | 8 of 12 | |
| 2 A, draws 0-2 | 0 of 3, applied nothing (q 0.02-0.03) | at the coarse-stage value | 0 of 3, runs away | 0, reverts | 0 of 3 |

Misses at 0.5 A end at E 2.8, 3.4, 4.9: it stopped at a size of 1-3 per its prompt, one round short. The agent now matches the plain loop where alignment is possible (9 vs 10 of 12) and refuses to act where it isn't. 3 runs at 2 A is a small sample; its coarse stage is unguarded here, so pairing it with guard v3's coarse revert is the obvious combination.

## Dec 15: is the coherence cliff a Monte Carlo artifact? (exp32_mc_check)

`ronch_pc` averages 8 random source positions and redraws them for every image. Their mean is a random rigid shift (sd src/sqrt(8)), as big as the defocus-step signal. Coarse stage only, 8 draws, 5 counts/px, median E after it at a 2 A source:

| Source model | redraw 8 (exp26) | frozen 8 | redraw 64 | frozen 64 (smooth, identical every frame) |
|---|---|---|---|---|
| Median E | 438 | 94 | 325 | 254 |

Point source: 14.5. The smooth frozen blur, which is what a real gun gives, still breaks the defocus-step coarse stage, so the cliff is physics. exp26 overstated it (438 vs 254). Frozen 8 looked better only because 8 discrete copies keep sharp speckle. All later runs use frozen 64.

## Dec 15: aberrations of a real Themis from probe-shift local magnification (exp34)

Weizmann 17041454 (non-filtered), five 6 x 6 blocks of scan positions spread over the 200 x 200 scan. Per patch (64 px, grid 16 px, inside 0.8 of the disc), the cross-power spectrum of frame pairs one scan step apart (7.06 A in x and in y) is summed over the block, after a 3 px blur and after subtracting the block's mean frame. Fit: grad W(th1) - grad W(th2) = Q s, with Q the scan-to-specimen rotation shared by all blocks. Detector scale 0.652 mrad/px from the metadata (75 um pixels, 0.115 m); the disc is 60 mrad in radius at that scale.

What it took:

| Try | Result |
|---|---|
| Phase correlation (whitened), 1.5 px blur | median shift 7 px where exp19 saw 16.7, peak quality 0.08: noise |
| Plain cross-correlation, 3 px blur | every shift 0: the static part of the frame (aperture edge, detector pattern) wins |
| ... minus the block's mean frame | 14-16 px per step, IQR under 1 px |
| Rotation free per block | rotation 43-214 deg between blocks, C1 ~ 0 with A1 ~ 70 nm: a mirrored scan makes plain defocus look like two-fold astigmatism |
| One rotation for all blocks, mirror or not | both fit to the same rms (0.2-1.8 A per block). Unmirrored chosen on physics: a deliberately defocused probe |

Result, unmirrored, scan rotation 87.4 deg:

| Block (row, col) | C1 nm | A1 nm | B2 nm | A2 nm | C3 um |
|---|---|---|---|---|---|
| 40, 40 | 69.7 | 2.7 | 21.6 | 28.0 | 0.38 |
| 40, 140 | 70.3 | 3.1 | 18.4 | 42.2 | 0.19 |
| 140, 40 | 68.6 | 0.6 | 6.4 | 8.3 | 0.03 |
| 140, 140 | 70.5 | 10.2 | 26.0 | 54.6 | -1.08 |
| 90, 90 | 73.0 | 1.4 | 33.0 | 24.3 | -0.66 |
| mean | 70.4 | 2.9 | 17 | 26 | -0.23 |

C1 agrees to 2% between blocks (68.6-73.0 nm; foil height can differ by a few nm across a double film). A1 under 3 nm in 4 of 5 blocks. C3 within ±1 um of zero, as a probe-corrected column should be. B2 and A2 are measured to about 10-20 nm, and the A2 axis is not stable. Absolute values scale with the assumed detector calibration (C1 with k^-2, B2 with k^-3, C3 with k^-4); the agreement between blocks does not. Same frames show no Thon rings at all (exp25), so ring-based methods measure nothing here.

## Dec 15: probe-shift coarse stage vs defocus step under a smooth source (exp33)

Coarse stage only, 4 rounds at 60 nm, 8 draws (exp26 seeds), 5 counts/px, source frozen 64 samples. Probe shift by rolling the film (whole grid pixels, dx 0.193 A), shifts in x and y, fit grad W(th1) - grad W(th2) = s with Huber reweighting.

First try at 7 and 20 A shifts failed (match quality 0.45): the shadow moves ~4.4 px per A at 60 nm, so 7 A is ~30 px, too far for a 48 px patch. The "bigger signal" argument was wrong: a usable probe shift gives about the same detector shift as the 5 nm defocus step at the disc edge. Its real advantages are a uniform signal (the defocus-step signal vanishes at the disc center) and commuting with the source blur.

Median E after the coarse stage:

| Source sd | 0 | 1 A | 2 A | 5 A |
|---|---|---|---|---|
| defocus step | 14.3 | 54.5 | 254 | 553 |
| probe shift 1.5 A | 5.1 | 9.8 | 85 | 553 |
| probe shift 3 A | 4.2 | 8.2 | 116 | |

## Dec 15: probe-shift-only loop (exp35)

8 rounds, one probe-shift pair per round. Fixed 60 nm plateaus at E ~5.8; walking in (60 to 15 nm) is worse (6.6). Zero-aberration readings show why: a C1 bias of 26-31 A at 60 nm, 40-45 A at 30 nm, 20 A at 90 nm, 11-13 A at 150 nm, 7-11 A at 250 nm; every other term under 0.6 units. The shadow is an in-line hologram, more geometric further from focus. Walking out (60, 60, 60, 150, 150, 250, 250, 250 nm): point source 3 of 4 aligned, median 1.9, 24 images; 1 A 0 of 4, median 6.7.

## Dec 15: full loop with the probe-shift coarse stage (exp36), and where probe shifts stop (exp35)

exp26 loop (coarse stage, then 6 Lupini rounds at 300/350/400 nm), smooth source (64 frozen samples), 5 counts/px, 12 draws. Coarse stage: defocus step (exp26) or probe shift (60, 60, 60, 150, 150 nm, 15 images).

| Source sd | Coarse | Aligned of 12 | Median E after coarse | Median final E | Mean score |
|---|---|---|---|---|---|
| 0 | step | 12 | 14.3 | 1.3 | 97.9 |
| 0 | shift | 11 | 3.1 | 1.5 | 92.1 |
| 0.5 A | step | 10 | 25.5 | 2.1 | 85.7 |
| 0.5 A | shift | 10 | 5.3 | 2.0 | 85.7 |
| 1 A | step | 1 | 52.9 | 5.4 | 25.3 |
| 1 A | shift | 1 | 7.1 | 4.7 | 26.1 |
| 2 A | step | 0 | 220 | 144 | 0 |
| 2 A | shift | 0 | 18.8 | 16.4 | 0.1 |

The coarse stage is 4-12x better and no longer runs away (2 A: 19 instead of 220, no guard needed), but the aligned counts don't move: from 1 A the Lupini rings are the limit.

Probe shifts alone as the fine stage (exp35, walk-out schedule, 8 draws), with E also computed without the C1 term (C1 can be set by image sharpness, exp10):

| Source | Images | Aligned | Median E | Median E without C1 |
|---|---|---|---|---|
| 0 | 24 | 6 of 8 | 2.1 | 0.9 |
| 1 A | 24 | 0 | 5.8 | 4.9 |
| 1 A, 4 specimen areas | 96 | 2 | 4.2 | 3.2 |
| 2 A | 24 | 0 | 10.4 | 10.2 |

Four areas cut the 1 A residual from 5.8 to 4.2 (pure noise would give 2.9): part noise, part bias. Plateau for full alignment under a finite source; stopped here.

## Dec 15: same measurement on the energy-filtered scan (exp34, ELA_ZLP_DoubleLayer)

Second, independent scan of the same specimen through the CEFID energy filter. Energy filtering changes contrast, not geometric aberrations. Same blocks, B = 6, same detector scale assumption.

| Block | C1 nm (unfiltered / filtered) | A1 nm | C3 um | rms A |
|---|---|---|---|---|
| 40, 40 | 69.7 / 69.6 | 2.7 / 2.0 | 0.38 / 0.21 | 0.87 / 1.21 |
| 40, 140 | 70.3 / 73.0 | 3.1 / 1.8 | 0.19 / -0.37 | 1.34 / 0.57 |
| 140, 40 | 68.6 / 69.4 | 0.6 / 0.2 | 0.03 / -0.13 | 0.17 / 0.19 |
| 140, 140 | 70.5 / 86.1 | 10.2 / 11.8 | -1.08 / -1.84 | 1.56 / 2.69 |
| 90, 90 | 73.0 / 78.6 | 1.4 / 0.4 | -0.66 / -1.07 | 1.81 / 1.82 |

Shared scan rotation 87.40 vs 87.45 deg. The aperture disc is 87.8 px in radius through the filter vs 92.7 px without: a 5.6% change in angular scale, which the fixed physical aperture lets us correct (C1 scales as 1/k): filtered median C1 73.0 becomes 69.1 nm vs 70.3 unfiltered. Block (140, 140) is the outlier in both (worst rms; the gold particle area). B2 and A2 stay at the 10-30 nm level with unstable axes: not resolved by this data.

## Dec 15: parallax (tilt-corrected BF) on the whole scan (exp37, both Weizmann files)

The ptychography-family step after exp34: every detector pixel is a bright-field image of the specimen over all 40000 scan positions, shifted by grad W(theta) / scan step. Detector binned 4x4 (1520 pixels inside 0.9 of the disc), images high-passed (sigma 12 scan px), shift read against an iteratively sharpened reference (4 passes), then the exp34 least squares with one shared scan rotation and a Huber reweighting. Same detector scale assumption (0.652 mrad/px) and the same mirror choice (unmirrored, deliberately defocused probe; the mirrored fit again gives C1 ~ 0 with A1 ~ 66 nm).

Windowed FFT correlation was tried first: rms 2-23 A, quadrants disagreed (C1 46-71 nm). Normalized overlap correlation at integer shifts plus a parabola (`align/xcorr.py`) fixed it: rms 0.5-0.9 A.

| Region | C1 nm (unfiltered / filtered) | A1 nm | B2 nm | A2 nm | C3 um |
|---|---|---|---|---|---|
| full 200x200 | 66.03 / 65.15 | 0.62 / 0.85 | 0.7 / 1.2 | 0.6 / 0.2 | 0.16 / 0.18 |
| q00 | 67.65 / 66.57 | 0.74 / 0.76 | 2.5 / 2.7 | 3.8 / 3.5 | 0.21 / 0.18 |
| q01 | 66.14 / 65.14 | 1.86 / 2.81 | 1.3 / 1.1 | 2.7 / 2.2 | 0.23 / 0.20 |
| q10 | 67.35 / 67.15 | 0.34 / 0.38 | 2.6 / 2.6 | 2.0 / 1.7 | 0.02 / 0.04 |
| q11 | 59.27 / 57.26 | 3.04 / 5.12 | 1.9 / 2.8 | 3.2 / 1.6 | 0.53 / 0.11 |

Scan rotation 267.08 / 267.84 deg (exp34's 87.40 plus the 180 deg sign of image shift vs probe step). B2 and A2, 10-30 nm with unstable axes from probe shifts, are now below 4 nm in every quadrant of both files: the scan resolves the fine terms. q11 reads ~9 nm lower C1 in both files with the same A1 axis: a real specimen height step (double-layer foil), not noise. Filtered and unfiltered agree to 1.3% in C1 with no disc-size correction, so the exp34 5.6% correction is not needed (the disc radius from the binned data is 97.6 px in both files). C1 66 nm vs 70.4 from probe shifts: exp36 measured the probe-shift C1 reading ~5% high at this defocus (in-line hologram bias), and the parallax sim (exp38) reads a 30 nm defocus back as 30.05 nm.

Figure `align/results/fig_wz_parallax.png`: plain BF vs the parallax-corrected image (shift-and-add on a 2x grid), and the shift field.

## Dec 15: parallax as the fine stage in simulation (exp38)

64x64 scan, 0.97 A step, 30 nm deliberate defocus, 2048 grid, random film with 3 A features (the twin's 0.75 A film aliases at this step: a 30 nm defocus read back as 11 nm). Source applied as a Gaussian blur of the 4D data along the scan axes (exact for an incoherent source). Detector binned 8x8, Poisson noise at the given mean counts per bin (320 = 5 counts/px). Start: a tenth of each draw (E ~ 20, what the probe-shift coarse stage hands over at 1-2 A, exp36). Two rounds, 12 draws. Calibration: a pure 30 nm defocus reads 30.05 nm.

| Source sd | Counts per bin | Median E: start / round 1 / round 2 | Aligned (E <= 2.6) | Ronchigram loop, same source (exp36) |
|---|---|---|---|---|
| 0 | 320 | 21.1 / 2.23 / 0.20 | 12 of 12 | 12 of 12 |
| 1 A | 320 | 21.1 / 2.32 / 0.25 | 12 | 1 |
| 2 A | 320 | 21.1 / 2.00 / 0.49 | 12 | 0 |
| 5 A | 320 | 21.1 / 3.09 / 1.47 | 10 | 0 |
| 2 A | 20 (0.3 counts/px) | 21.1 / 2.08 / 0.56 | 11 | |

The coherence cliff is gone: a finite source blurs each virtual image but does not move it, and the shift is all the fit uses. Cost: one 4096-frame scan per round (two rounds) instead of a handful of Ronchigrams, which a 4D-STEM detector takes in seconds. Not tested: detector blur, scan distortion, drift, and starting from a raw draw (shifts beyond a 62 A scan need a coarse stage first, e.g. probe shifts).

## Dec 15: local defocus map over the Weizmann scan (exp40)

Parallax per tile, scan rotation fixed at the full-field value. The full 10-term fit per tile fails below 50x50 positions (8x8 tiles of 25x25: C1 from -25 to 70 nm, files disagree). Holding the other terms at the full-field fit and fitting C1 alone:

| Tiles | Agreement between files | Result |
|---|---|---|
| 4x4 (50x50 positions, 35 nm) | within ~2 nm per tile (max 5.4) | 13 tiles at 63-68 nm, three at 48-55 nm in both files |
| 8x8 (25x25) | none | noise: the shift measurement fails on tiles this small, not the fit |

The three low tiles are the ones crossed by the thick dark curved lines in the corrected image (folded foil edges), figure `align/results/fig_wz_height.png`. Consistent with folds standing ~15 nm off the foil plane, but a bias from the strongest-contrast feature in a tile would look the same; not separated.

## Dec 15: end to end from raw draws (exp39)

Draws 0-11 as raw draws (median E 211), 5 counts/px Ronchigrams with 64 frozen source samples, 320 counts per 8x8 bin for scans, one 3 A-feature film for both. Fine stage: 3 parallax rounds at 0.97 A step (64x64). Coarse stage either the exp36 probe-shift schedule (15 Ronchigrams) or 2 parallax rounds at a 3.9 A step (64x64, 250 A field).

| Coarse stage | Source sd | Median E after coarse | Median final E | Aligned | Ronchigram loop (exp36) |
|---|---|---|---|---|---|
| probe shift | 1 A | 16.0 | 0.19 | 12 of 12 | 1 |
| probe shift | 2 A | 14.1 | 0.38 | 12 | 0 |
| probe shift | 5 A | 348 | 491 | 0 | 0 |
| scan, 3.9 A step | 2 A | 0.60 | 0.45 | 10 | |
| scan, 3.9 A step | 5 A | 1.21 | 1.24 | 12 | 0 |
| scan, 3.9 A step | 10 A | 75.9 | 151 | 0 | |

At 5 A the Ronchigram coarse stage diverges and the scan coarse stage does not. The scan coarse stage lost draws 6 and 8 at 2 A (final 113 and 10) that probe shifts aligned; not diagnosed (likely a correlation peak beyond the +-16 px search on the coarse scan). Limit of the all-scan pipeline: between 5 and 10 A source sd, against 0.5-1 A for every Ronchigram method we ran.

## Dec 15: what a real scan adds, and a self-calibration (exp41)

Fine stage as exp38 (a tenth of each draw, 2 A source, 320 counts per bin), 12 draws, 3 rounds. blur: detector sd 2 px. drift: 5 A per 4096-frame scan, random direction, row-order frames. distort: scan y step 3% long, 2 deg shear, unknown to the fit. all: the three together.

| Arm | Median E per round | Final median | Aligned |
|---|---|---|---|
| none | 21.1 / 2.0 / 0.49 / 0.40 | 0.40 | 12 of 12 |
| blur (2 rounds, exp41.txt) | 21.1 / 1.85 / 0.45 | 0.45 | 12 |
| distort (2 rounds) | 21.1 / 3.72 / 1.48 | 1.48 | 12 |
| drift | 21.1 / 4.27 / 3.01 / 3.02 | 3.0 | 2 |
| all | 21.1 / 3.71 / 2.98 / 3.39 | 3.3 | 5 |
| none + cal | 21.1 / 2.0 / 0.49 / 0.62 | 0.62 | 12 |
| drift + cal | 21.1 / 4.27 / 3.01 / 0.49 | 0.49 | 12 |
| distort + cal | 21.1 / 3.72 / 1.48 / 0.63 | 0.63 | 12 |
| all + cal | 21.1 / 3.71 / 2.98 / 0.65 | 0.65 | 12 |

Drift in a row-order scan stretches the slow axis (5 A over 64 rows: ~8%), a scan-scale error. It lands only in C1 and A1: zeroing those two leaves E 0.1-0.26 (4 draws each, drift and all). Calibration ("+cal"): a second scan at a known extra -10 nm of defocus. With true shift = T x measured shift, the linear part of the measured shifts is T^-1 C1, so the difference of the two fitted linear maps (a free 2x2, the higher-order terms fitted alongside) is T^-1 DC; invert, map the shifts back, refit. The corrector's defocus is the ruler. Done on the last round only: from E ~ 20 the free linear map soaked up higher-order terms (T up to 1.8); from E 2-4 it read the identity to 1% with no distortion and the 7.5% stretch with all. A +20 nm step pushed shifts past the +-16 px search and failed. Cost: one extra scan. It costs a little on clean data (0.40 to 0.62) and rescues drift from 2 to 12 aligned.

## Dec 15: closing the gaps (exp39b, exp42, second dataset, prior art)

**Edge peaks (exp39 losses).** Draws 6 and 8 at 2 A with the scan coarse stage had shifts pinned at the +-16 px search edge, fed into the fit as if real. `xcorr.peak` now gives an edge peak height 0 (dropped from the fit) and the sim search is +-24 px. Both draws then align (0.46, 0.15 from 113, 10). All-scan pipeline rerun (exp39b), raw draws, 12 each:

| Source sd | Median E after coarse | Median final | Aligned |
|---|---|---|---|
| 1 A | 0.33 | 0.18 | 12 of 12 |
| 2 A | 0.27 | 0.38 | 12 |
| 5 A | 0.85 | 1.38 | 11 (the miss ends at 2.63) |

**Twin's own film (exp42).** R.film statistics (0.75 A features, random seed per draw, never the seed-99 film), 0.39 A step, 64x64 scan (25 A), 10 nm deliberate defocus, fine stage from a tenth of each draw, 3 rounds, no calibration, with the edge fix:

| Source sd | Median E per round | Aligned | Ronchigram loop (exp36) |
|---|---|---|---|
| 0 | 21.1 / 6.36 / 0.29 / 0.09 | 12 of 12 | 12 |
| 1 A | 21.1 / 7.63 / 0.31 / 0.15 | 11 | 1 |
| 2 A | 21.1 / 11.6 / 1.84 / 1.01 | 10 | 0 |

Weaker than on the 3 A film (12/12 at 2 A): a 2 A source blurs 0.75 A features away, leaving only their low-frequency tail. Before the edge fix the same run gave 8 / 6 / 5 (exp42_r16.txt). The defocus-ruler calibration was not rerun on this film.

**Second dataset (Weizmann 10629667), dead end.** Themis 200 kV carbon, 128x128 scan, 512 px detector at 29.5 mm camera length (0 and +60 deg tilt, which would have given a known height gradient). The bright-field disc is one detector pixel across (half-max radius 0.6 px, 2.5 mrad/px): near-parallel nanobeam diffraction, no shadow image, nothing for parallax. Loader generalized in exp37 anyway.

**Prior art:** `align/PRIOR_ART.md`. The measurement (tcBF / parallax) is established and gets cited; the Ronchigram-vs-scan comparison against source size and the in-loop defocus-ruler calibration had no prior in our search.

## Twin fork head-to-head (align/twinfork)

TEM-view fork (`vendor/TEM-view` @ 54f8bba plus `align/twinfork/coherence-scan.patch`): Ronch.compute averages 16 fixed Gaussian source samples (sd = sourceSize/2.355) as phase ramps, and `scan4d` returns binned coherent frames over a rolled film, blurred along the scan axes by the source. Checks (`check.py`): 0.05 A vs ronchsim corr 1.00000; 2 A vs ronchsim over the same samples 1.00000; 3x3 scan vs rolled ronchsim frames 1.00000.

Head-to-head (`run.py`), `corrector-ronch` seeds 1-10, kV 200, Cs held at 0, twin's own score; Poisson at 5 counts/px for the ring arm, matched dose for the scan arm. Signs calibrated outside any challenge (coarse +1, fine -1).

| Source (A) | Ring: mean, aligned | Scan: mean, aligned |
|---|---|---|
| 0.05 | 83.7, 9/10 | not run |
| 1 | 67.3, 4/10 | 100.0, 10/10 |
| 2 | 0.2, 0/10 | 100.0, 10/10 |

Ring's 83.7 at 0.05 A vs 90.9 on the leaderboard is the added shot noise. Scan episodes take about 13 min each (scan4d at 0.06 s per frame). Raw output: `align/results/twinfork.txt`.

## Fast scan tuner and the agent on the twin fork (Dec 16)

Fine-stage size, seeds 1-3 at 2 A (`twinfork_fast.txt`; FINE = scan side, step, rounds, search radius):

| Fine stage | s / episode | Scores |
|---|---|---|
| 64x64, step 2, 3 rounds (first run) | ~780 | 100, 100, 100 |
| 32x32, step 4, 2 rounds | 107 | 100, 100, 90 |
| 24x24, step 5, 2 rounds | 60 | 100, 100, 100 |
| 16x16, step 8, 2 rounds | 28 | 100, 100, 39 |
| 12x12, step 10, 2 rounds | 17 | 0, 0, 0 |

24x24 on seeds 1-10 (`twinfork_fast10.txt`): 1 A mean 100.0, 10/10; 2 A mean 99.8, 10/10; ~60 s each.

Agent v1 (`align/twinfork/agent.py`, Opus 5.5 medium; tools ring_check, coarse_round, scan_round, apply, discard,
undo, stop; not told the source size). Pilot seeds 1-3 at 2 A: 3/3 at 100, $0.34. Full set seeds 1-10:

| Source | Aligned | Mean | Cost |
|---|---|---|---|
| 0.05 A | 10/10 | 99.3 | $0.83 |
| 1 A | 10/10 | 99.8 | $0.82 |
| 2 A | 8/10 | 86.5 | $0.97 |

About 85 s and $0.08 per episode. Every episode: ring_check first (q 0.024-0.031 on every gun, because it ran
from far out), discard, coarse rounds to size < 30, two scans. Its stated reason, "gun not coherent", is wrong at
0.05 A. Misses (2 A seeds 4, 10: 38, 71) stopped with the last scan's correction unapplied, as the prompt said.
v2 prompt fixes both.

## Leaderboard corrector: where the points go (exp44-46, Dec 16)

exp44, held-out twin seeds 101-120, leaderboard corrector (`submission.py`):

| Fine-stage defoci (nm) | Images | Mean score | >= 90 |
|---|---|---|---|
| 40-130 step 10 (leaderboard) | 20 | 36.9 | |
| | 30 / 40 | 82.2 / 82.2 | (one fine round) |
| | 60 | 91.8 | 20/20 |
| | 148 | 90.7 | 20/20 |
| 40-120 step 20 | 24 / 30 / 40 | 85.4 / 96.2 / 93.7 | 5 / 20 / 20 of 20 |
| 40, 85, 130 | 24 / 30 / 40 | 83.5 / 77.8 / 75.2 | 0 |
| 70, 100 | 40 | 72.3 | 0 |

Every seed ends with B2 11-12 nm, A2 34-35 nm (phase 0.97-1.01 each); a grid of corrector nudges finds the true zero at the same offset on seeds 101 and 102 (B2 +60,-60 A; A2 -175,+350 A; residual there 3 and 6-7 nm).
exp45, ronchsim, same corrector: seed-99 film leaves B2 (-83, 79) A, A2 (198, -289) A on all 6 draws (sd 1-2 A);
random film per draw leaves B2 mean (32, 16) sd (50, 142), A2 mean (-86, -17) sd (230, 135). The offset is the
twin's film. Not applied (NOTES.md); audit finding 1 extended. The 96.2 at 30 images may be the same film luck:
exp46 checks it on random films.

exp46 (ronchsim, random film per draw, 16 draws, same draws for every row):

| Defoci (nm) | Images | Median E | Mean E | Aligned |
|---|---|---|---|---|
| 40-130 step 10 | 60 | 2.45 | 2.41 | 11/16 |
| 40-120 step 20 | 30 | 2.10 | 2.16 | 12/16 |
| 40-120 step 20 | 40 | 2.35 | 2.32 | 10/16 |
| 40-120 step 20 | 60 | 2.48 | 2.38 | 10/16 |

Adopted 40-120 step 20 with a 30-image cap. eval06, organizers' `evaluate.py` seeds 1-10: corrector 96.3 (28 images, 10/10), TEM 97.0, **leaderboard 96.7** (was 94.0).

## TEM task leftover (exp47, Dec 16)

Held-out seeds 101-120, submission through `tk.Sealed`: mean 96.25, 20/20 aligned. The loss is defocus: df_err
+0.3 to +1.1 nm on every seed (two clusters, ~0.3 and ~0.8-1.0 nm), A1 under 0.4 nm. Always overfocus, so a
correction would gain about 2 points on the task (~1 on the leaderboard). Not applied: the TEM task also has one
fixed specimen, and with no random-specimen TEM simulator we can't show the bias belongs to the fit rather than
the film (ring zeros depend on the lens, and two clusters argue against a constant film offset, but that is not
a test). Same rule as the corrector: change only what random specimens support.

## Final twin head-to-head (Dec 16, `align/results/twinfork_final.txt`)

| Source (A) | Ronchigram entry, 28 images: mean, aligned | Scan tuner: mean, aligned |
|---|---|---|
| 0.05 | 87.3, 10/10 | |
| 1 | 77.8, 6/10 | 100.0, 10/10 (`twinfork_fast10.txt`) |
| 2 | 0.0, 0/10 | 99.8, 10/10 |
| 3 | | 85.6, 9/10 (12 px coarse scan round) |
| 5 | | 0.0, 0/10 |

Shot noise in both arms (5 counts/px Ronchigrams, 320 counts per scan bin), official seeds 1-10, twin's score.

## Stability check (Dec 16)

| Run | Result |
|---|---|
| `evaluate.py` seeds 11-50, both tasks | corrector 96.0, TEM 96.2, leaderboard 96.1, 40/40 aligned each |
| Recorded ring command (`run.py 1-10 0.05,1,2 ring`), fresh clone | identical to `twinfork_final.txt` per seed |
| Second noise draw (`run.py 1-10 1,2 ring,scan`, run twice, identical) | ring 1 A 6/10 (76.8), 2 A 0/10 (2.2); scan 1 A 10/10 (100.0), 2 A 10/10 (98.4) |

`run.py` draws all shot noise from `np.random.default_rng(0)` created once, so the draw a seed gets depends on what ran before it in the same command.

## Third noise draw (Dec 16)

| Seed | Draw 1 (final) | Draw 2 (redraw) | Draw 3 |
|---|---|---|---|
| 1| 63|73|90 |
| 2| 99|90|87 |
| 3| 93|37|94 |
| 4| 71|77|32 |
| 5| 57|89|75 |
| 6| 97|98|98 |
| 7| 81|93|83 |
| 8| 45|100|81 |
| 9| 91|52|81 |
| 10| 81|59|91 |
| aligned | 6/10 | 6/10 | 9/10 |

Ring entry, 28 images, 1 A source sd. At 2 A all three draws give 0/10.

## Dec 17: held-out agent, scan repeat draws, low-dose scan tuner

| Run | 1 A | 2 A | File |
|---|---|---|---|
| Agent v3, seeds 11-20 (~0 A: 10/10) | 10/10, rings + scan | 10/10, scan only | `twinagent_v3_src*_11-20.json` |
| Scan tuner, NOISE=1 / NOISE=2 | 10/10 / 10/10 | 10/10 / 10/10 | `twinfork_scan_draws.txt` |

Scan tuner at 2 A, seeds 1-10, by dose per frame (counts per 8 x 8 binned pixel; 320 = 5 counts/px):

| Dose per round | Total vs Ronchigram entry | Aligned | Mean |
|---|---|---|---|
| 320, 320 | ~40x | 10/10 | 99.8 |
| 40, 40 | ~5x | 8/10 | 87.0 |
| 16, 16 | ~2x | 7/10 | 75.1 |
| 8, 8 | ~1x | 5/10 | 66.2 |
| 4, 12 | ~1x | 7/10 | 81.3 |
| 12, 4 | ~1x | 3/10 | 51.9 |
| Ronchigram entry, 28 images | 1x | 0/10 | 0.0 |

## Dec 17: binomial intervals (Wilson 95%, per-run success)

| Result | Count | 95% interval |
|---|---|---|
| Ronchigram entry, 1 A FWHM, 3 draws | 21/30 | 52-83% |
| Ronchigram entry, 2 A FWHM, 3 draws | 0/30 | 0-11% |
| Scan tuner, 1 A FWHM, 4 draws | 40/40 | 91-100% |
| Scan tuner, 2 A FWHM, 4 draws | 40/40 | 91-100% |
| Scan tuner, 3 A FWHM, 3 draws | 22/30 | 56-86% |
| Scan tuner, equal dose, 1 A, 1 draw | 10/10 | 72-100% |
| Scan tuner, equal dose (4,12), 2 A, 3 draws | 21/30 | 52-83% |
| Drift + calibration, 2 A, 3 draws | 29/30 | 83-99% |
| Drift, no calibration, 1 draw | 3/10 | 11-60% |
| Agent v3, seeds 1-20 | 59/60 | 91-100% |
| Agent v3, held-out 11-20 | 30/30 | 89-100% |
| Leaderboard corrector, seeds 1-10 | 10/10 | 72-100% |

Draws reuse seeds 1-10, so runs are not fully independent; the intervals understate the spread over seeds.

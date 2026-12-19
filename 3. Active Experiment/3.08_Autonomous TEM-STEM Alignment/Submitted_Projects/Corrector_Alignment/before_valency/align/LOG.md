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

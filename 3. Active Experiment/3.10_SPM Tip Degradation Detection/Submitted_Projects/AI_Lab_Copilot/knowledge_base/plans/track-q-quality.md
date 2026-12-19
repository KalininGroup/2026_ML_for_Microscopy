# Track Q: the quality score (challenge 1.12)

Status: Q1c and Q1d done, report card of the 40 real files done, B3 works with the true tip. Updated: 2026-12-15.
This page is the handoff of track Q. The session that runs the track keeps the "State"
section current; other sessions do not edit this page.

## Start here
Read, in this order: [protocol](../protocol.md), [current task](../current-task.md),
[milestone plan](2026-12-15-milestone-plan.md) (rules and packages Q1c, Q1d, B3),
[Nanosurf dataset](../concepts/nanosurf-roughness-silicon-dataset.md),
[quality score and noise research](../concepts/quality-score-noise-research.md) (noise entry points, validation
protocol in section 3), [novelty re-check](../concepts/novelty-claims-recheck.md) (FRC objections, alternatives,
ranking), the critique section "Quality score" in [critique](2026-12-15-overview-critique.md).

## Scope
Quality has two parts (user decision). This track owns both scores and the second signal, the "quality alarm".
- General image quality: noise, drift, vibration, electronics, feedback. Reference-free. This is the core of 1.12
  and it is chosen by experiment.
- Tip part: once a tip is estimated, reference images of the operator's sample class simulated with a fresh tip
  against the estimated tip ("at most X % with this tip"), plus the three-step chain.

## Owns
`copilot/quality/`, the metric bench and its sweep scripts, the loader for the Nanosurf files. Needs from track B:
the rough-silicon generator and `afm_sim`. Does not edit simulator, detector or control code.

## Packages, in order
1. Q1c metric bench: sweeps of noise, gains, speed, vibration, drift and tip on rough silicon and one structured
   class; every candidate against the true image error (truth: the surface, and the surface dilated by the true
   tip). Small sweep first, full sweep overnight.
2. Q1d choose the metric and apply it to the 40 Nanosurf files.
3. B3 tip part on reference images, checked against truth on simulation.

## What is settled, and what the experiment must answer
- Settled by the user: trace against retrace is the core comparison; that it cannot see tip artefacts shared by both
  directions is accepted, because the tip has its own part. The scan angle of the Nanosurf data is not relevant.
- Settled by the data: even/odd-line splits count real surface as noise on this data; the spectrum has no white
  floor to fit; line-offset jumps (0.5-1 nm) are the largest disturbance and vanish under per-line levelling, so
  they need their own part.
- To work out (the user expects this to need care): separating signal from noise in the trace/retrace pair.
  Known issues: a lateral shift of 1-3 px that depends on the session (sub-pixel registration); feedback lag acts
  in opposite directions in the two passes, so the direction-odd part is feedback and the direction-even part is
  surface plus tip; noise is correlated along the fast axis; drift and vibration are common to both passes;
  repeat frames of the same area (20-80 nm drift) give an independent noise estimate to check against.
- Pass criteria: the score follows the true error across the sweeps, is not improved by low gains or smoothing
  (measured in `afm_sim`: Ki 500 gives 10.7 pm noise but 86 pm tracking error; Ki 8000 gives 27.6 pm and 9 pm), drops
  for disturbances common to both passes, and can say "mostly noise".
- Candidates: pair subtraction with cross-covariance; the same per spatial frequency, reported as a repeatability
  limit in nm; single-channel correlation extrapolation as a cross-check; the error channel for tracking; a slow-
  axis part for line jumps and stripes; a common unit for both parts (smallest repeatable detail in nm); a learned
  estimate from the transformer (track T) as a comparison.
- Real data can validate only the noise part, the stability across repeats and the order of the sessions. There are
  no sweeps, no tip change and no labels in it.

## State
Newest first. Updated: 2026-12-16, late evening (session `Nick-Quality_Continue4`, PC Nick; predecessor `Nick-Quality_Continue3`).

### Handoff: start here
Snapshot: [session](../sessions/2026-12-16-213800-pc-nick-track-q-report-check.md), before it [session](../sessions/2026-12-16-210410-pc-nick-track-q-page-contact-rule.md). In plain words: one real scan predicts which detail would come back in a repeat scan; feedback lag
costs more than noise in all 40 real scans; what repeats is not proven to be true; the score can steer a search for better scan settings.

**State:** nothing of track Q is running, nothing is uncommitted. Open: the users look at the one-bump page; check the 1.12 part of the public README (Tim-SimuScan drafts it). Recording Thursday 2026-12-17 08:00 to 10:00, numbers and clean-up until
12:00. Coordination through `Hack_Supervisor`. Push and pull without asking (user, 2026-12-16); publishing only by the users.

**Taken over by `Nick-Quality_Continue4`, late evening of 2026-12-16:**
- 1.12 numbers of the report draft recomputed on the 40 files: noise grade 0.72 to 0.84, lag grade 0.60 to 0.70, lag the larger part in 40 of 40, smallest reliable
  detail 11.0 to 25.0 nm as medians per group (single files 10.4 to 25.6), tip bound 40 nm in 40 of 40. `report_page.py --check` passes, with and without the files.
- Cut version of the short form (322 words) beside the approved one (508 words) in `results/track_q/writeup_1_12_draft.md`; **approved by the user on PC Nick, 2026-12-16 21:34**. Same answer: the report keeps "1.4 to 2.8 times faster", not the three single values.
- Report draft corrected (its section "Track Q's corrections"); comments on `publish/README_public.md` go to `Tim-SimuScan` through `Hack_Supervisor`. Main point: the README describes the older page with grades.
- `line_level.py`, waits for the users: the note "For the public export" below is older than their clearance of 2026-12-16. Proposed wording: "`copilot/quality/line_level.py`
  is a small part of a larger project of one of the authors. The users cleared it for publication on 2026-12-16. Only `results/track_q/levelling_test.py` uses it."
  The clearance was decided later. It is now fully cleared.
  Update 2026-12-17: The clearance was decided later. It is now fully cleared (publishing round, answer 15).

**2026-12-17, users (10:20, through `Hack_Supervisor`):** a learned settings predictor (one scan in, Ki, Kp, setpoint, line rate out; labels from `optimise()`, which stays
unchanged) is built by session `Shonak-Cont` on PC 3. Track Q sent it ranges, start settings, how `tune_report.py` measures, hard cases, used seeds and what must not
be claimed; it answers its questions. No heavy job on PC Nick (t13b trains there). Video slide: "No sign of a blunt tip" replaced by a short note such as "tip error unknown";
report page and tour keep the track's wording.

**0. Optimisation loop: done 2026-12-16** (final report on the unused seeds 901-908; numbers in "Optimisation loop" below).
- Code: `copilot/quality/tune_settings.py`, entry `optimise(surface, tip, *, pixel_size_nm, loop, line_rate_hz, noise=None, params=None, target_nm=None,
  max_scans=60, seed=0)`. Track B wraps it in an MCP tool: do not change the signature. The loop was not changed after seeing 901-908; a change
  needs new seeds.
- Rerun: `conda run -n microhack python results/track_q/tune_report.py 901 8 results/track_q` (PowerShell; Git Bash does not find `conda` on PC Nick) and
  `results/track_q/tune_cost.py 901 8`.
- **Approved by the users** (14:45, through `Hack_Supervisor`): the paragraph on tip degradation; the reward claim in the wording "The score works as a
  reward: the loop finds settings 1.4 to 2.8 times faster at equal error (simulation). A simpler reward does as well from good start settings; from a
  bad start on silicon only the score avoids accepting a worse image." Say this and no more.
- The 1.12 short form now covers the three asks of the challenge (score on the 40 files, reward, tip criterion). **Approved by the users
  as a whole (15:00).** New schedule: runs may go on until Thursday 08:00, everything is finalised during Thursday.

- **One page for a single `.nhf` file: done** (`copilot/quality/report_page.py`, section below). One layout, see "Page since 21:05"; layouts named a to e further down are gone from the code.
- **Two variants of the loop: done** (section below). Users, 16:00: accepted numbers stay, staged search in one clause only, the sentence on
  lost contact is in the text. The contact rule with the strip matched to the resonance replaces the fixed strip (section below). `optimise()` and the numbers of seeds 901-908 are untouched. The 1.12 draft was approved as a whole (15:00).

**1. Damage table with the final alarm: done 2026-12-16** (`model_v3`, section "Tip grade with the final alarm" below). Result: damage is
noticed sooner, the tip grade is as often too good as before. Commands (need `AUBURN_ROOT`, see `CLAUDE.local.md`; without a
model name the default alarm is used): `conda run -n microhack python results/track_q/tip_damage.py . <out.csv> [model_v1.npz]` and
`two_change_scans.py . [model_v1.npz]`.

**Work since the pause was lifted** (users' decisions 13:15, through the new `Hack_Supervisor`; details in the sections below):
- Error budget: in the demo, built and checked by track B: lag `tracking_nm`, noise from track B's own
  `copilot/mcp/budget.py`, tip `tip_error_nm` (reference surfaces, only when the tip is assessed). Three nm values, no percentages, no sum.
- Line warning: done, `copilot/quality/line_check.py`, in the demo; track B: no false warning in 96 more scans (also double tip, debris).
- Nanosurf still for the video: done, `results/track_q/repeat_still.png` (script beside it), handed to track B.
- 1.12 text: paragraph "A criterion for tip degradation" in the long form, waits for the users' approval. The double-tip sentence stays out
  (users, postponed). The video only promotes the solution; weak points go into the outlook (users).
- Optimisation loop with the score as reward: done, point 0. Evidence for the choice of reward in "Score as a reward" below.

**2. Write-up:** `results/track_q/writeup_1_12_draft.md`, short form (508 words, figure `summary_1_12.png`), cut version (322 words) and long form. Keep the
short form in step with wording changes of the users. Their decisions: repeat scan first, lag check second, two tiers
(Diana and Clara / Albert and Bob) and no ranking, half a page in the 2-page report.

**3. Answered by the user on PC Nick, 2026-12-16** ("yes to all 3", read as the first three open questions of this list):
wording of the short form approved; images and file names of the Nanosurf data may be shown publicly; `line_level.py` may be
published. This replaces the older "leave out" and "open" remarks on these points further down this page. Nothing is on the
allowlist yet. Condition from the users at 11:00, through `Hack_Supervisor`: Nanosurf images only with a reference to the
challenge data. Not yet confirmed by them: only a few example images in report and video, no scan files in the public repo.
**Graphite is left out of the text** (user, 2026-12-16, after the supervisor's view): the existing scans show no
reliable link between noise grade and scan speed, and the lag grade is not usable on lattice scans.

**4. Do not:** publish anything (the users do it at the end, as a copy with fresh history); add graphite; move the benches
out of the package (later, before publishing); change the band edges in `repeat.py` (would change reported numbers).

**Decided:** line wander is shown and does not change the grade; combined grade = worst of within-line error and tip;
tip grade is claimed with the true tip only, with the estimated tip as a demonstration for abrupt blunting.

**Figures fit for a report:** `results/track_q/report_card.png`, `results/track_q/repeat_figure.png`,
`results/track_q/structured_misses.png` (simulation).

**Scripts in `results/track_q/`** (usage in each docstring): `repeat_pairs.py` makes the JSON the others read (rerun
2026-12-15: identical to the stored file), `report_card.py`, `repeat_figure.py`, `cleaning_test.py`, `levelling_test.py`,
`smoothing_control.py`, `structured_misses.py`, `lag_compare.py`, `summary_figure.py`, `tip_damage.py`, `two_change_scans.py`. Anything that opens the Nanosurf files runs with `python -I`.

### Lag that cannot be measured, and the floor of the noise grade (2026-12-16, found by session Tim-SimuScan on graphite)
**Fixed: lag grade 1.0 for "could not be measured".** Only with heights alone: if too few frequencies are shared by both
passes, no lag can be fitted, and the code took it as zero. In `score.py` now `lag_grade` is NaN and `lag_assessed` False;
`within` then holds the noise only and is an upper limit. New self-checks for both cases.
- **None of the 40 Nanosurf files is affected**, neither with the error signal nor with heights alone. After the fix the report
  card table, the lag figure and the damage table (heights only, `model_v1`) came out identical. The self-checks of `score`
  and `segments` pass; `copilot.control.bench` was started and stopped (over 10 minutes), it uses the error signal,
  which the fix does not touch.

**Floor of the noise grade:** forward pass of one file against the backward pass of a file from another spot, 300 random pairs:

| | Median | 95 % below | Highest | The 40 real scans |
|---|---|---|---|---|
| with error signal | 0.01 | 0.09 | 0.15 | 0.76 to 0.85 (0.72 to 0.84 with the fitted scale) |
| heights alone | 0.01 | 0.06 | 0.12 | 0.73 to 0.83 |

- The floor depends on the data: 0.35 on the graphite scans (95 % below, number of Tim-SimuScan). So no fitted floor in the
  code. Instead the score reports `mostly_noise` when the noise grade is below 0.5, which by definition means noise as
  high as the structure, and lies above both floors. It does not change any grade.

### `metrics.py` reduced to what the score uses (2026-12-16, item M4 of the critic's list, approved by the users)
- `copilot/quality/metrics.py`: 11 numbers (`KEYS`) instead of 42, 458 lines instead of 670. `copilot/quality/candidates.py` (new):
  all other candidates, `CANDIDATES`, `spectra` and their self-check, built on the results of `metrics`. `bench` now uses
  `candidates`. The names of the numbers did not change.
- Checked against the old file, exact equality of every number: 40 real files and 27 made scans (simulated, random, all
  zero, NaN, very small), with and without error signal. Report card table identical; self-checks of `metrics`,
  `candidates`, `score`, `repeat`, `segments` pass; `bench --sweep tiny` runs.
- The ranking stays in `bench.py` until the benches leave the package (users: later, before publishing). `rows.csv` from
  before name the old module and version hash, so `bench` warns when it resumes them.

### Files for the public repo, current list (2026-12-16, 16:20; nothing is on the allowlist, the users clear it)
**Program:** `copilot/quality/` `__init__.py`, `metrics.py`, `score.py`, `repeat.py`, `nhf.py`, `segments.py`, `line_check.py`, `tune_settings.py`, `tune_variants.py`, `report_page.py`, `lateral.py`.
**Evidence, real data** (`results/track_q/`): `repeat_pairs.py`, `report_card.py`, `report_card.csv`, `lag_compare.py`, `smoothing_control.py`, `repeat_figure.py`, `summary_figure.py`.
**Evidence, simulation:** `copilot/quality/` `candidates.py`, `bench.py`, `repeat_bench.py`; `results/track_q/` `structured_misses.py`, `tip_damage.py`, `tune_report.py`, `.txt`, `.csv`,
`.png`, `tune_cost.py`, `variants_report.py`, `.txt`, `.csv`, `scanner_check.py`, `.txt`, `matched_check.py`, `.txt`, `matched_loop.txt`, `.csv`.

| Figure | Shows Nanosurf data? |
|---|---|
| `repeat_figure.png`, `repeat_still.png`, `report_page_example.png` | **yes, the recorded surface: needs the reference to the challenge data** |
| `summary_1_12.png`, `report_card.png`, `lag_compare.png`, `report_card.csv` | values and file names from the files, no image: give the same reference |
| `tune_report.png`, `structured_misses.png` | no, simulation |

- Needed from other tracks: `copilot/contracts.py`, `copilot/sim/`, `copilot/samples/`, `copilot/mcp/real.py` (spike surface for `tune_settings` and `line_check`); for `segments.py` and
  `tip_damage.py` also `copilot/tracker/`, `copilot/detect/`, `copilot/official/`.
- Leave out: the `.nhf` files, `writeup_1_12_draft.md` (links into the KB), `placeholder.py`, `line_level.py`, `levelling_test.py`, `cleaning_test.py`, side tests not used in the text
  (`reward_check.py`, `noise_lag_truth.py`, `line_check_real.py`, `two_change_scans.py`, `repeat_still.py`).
- Before publishing: `nhf.py` names a KB page in its docstring (allowed by the users; the denylist entry has to be adjusted). List files one by one, not the folder.

### Older proposal of the public files (2026-12-16 morning, replaced by the list above)
| Group | Files | Why |
|---|---|---|
| Core | `copilot/quality/` `__init__.py`, `metrics.py`, `score.py`, `repeat.py`, `nhf.py`, `segments.py` | the score, the repeat check, the loader, the link to the tip estimate |
| Evidence, real data | `results/track_q/` `repeat_pairs.py`, `report_card.py`, `lag_compare.py`, `smoothing_control.py`, `cleaning_test.py`, `repeat_figure.py` | every real-data number of the write-up |
| Evidence, simulation | `copilot/quality/candidates.py`, `bench.py`, `repeat_bench.py`, `results/track_q/structured_misses.py` | the sweeps |
| Figures | `report_card.png`, `structured_misses.png`, `lag_compare.png`, `repeat_figure.png` | see the question on Nanosurf below |
| Optional | `results/track_q/tip_damage.py`, `two_change_scans.py`, `report_card.csv` | not used in the write-up |
| **Leave out** | `line_level.py`, `levelling_test.py`, `placeholder.py`, `writeup_1_12_draft.md` | cleared for publication later; needs the first; stand-in only (`bench.py` names it as a fallback); draft links into the KB |

- List files one by one, never the folder `copilot/quality/`: a folder entry would publish `line_level.py` too.
- Needed from other tracks: `copilot/contracts.py`, `copilot/sim/` (`afm_sim`, `dilate`), `copilot/samples/` (`silicon`, `silicon_wave`,
  `microstructure`); for `segments.py` also `copilot/tracker/`, `copilot/detect/`, `copilot/official/`, `scripts/auburn_fast.py`.
- Users, 2026-12-16: the knowledge base may be mentioned in comments; the denylist entry is adjusted before publishing.
- Question to the users: may images and file names from the Nanosurf data be shown publicly? `repeat_figure.png` shows
  the recorded surface. No statement on this was found in the dataset page. The `.nhf` files themselves stay out.

**New default tip alarm (`model_v2`, since 2026-12-16):** self-check of `segments.py` passes with v2 and v1, nearly the same
result (events at lines 303 and 816 against 301 and 811). All tracker-based numbers on this page (damage table, 12 two-change
scans) were made with v1 and not rerun. The report card and the repeat check use no tip alarm.

### Lag grade checked against the heights alone; what `line_level.py` is used for (2026-12-16, for the users' regroup)
**Lag grade.** The report card takes it from the error signal: the part both passes share, times a scale fitted per run
(median). The structure it is divided by is height plus scaled error. New check on the 40 files, `results/track_q/lag_compare.py`
(31 s) and `lag_compare.png`: the same grade from the forward/backward height difference alone (direction-odd part).

| Run | Error signal (report card) | Heights alone | Heights, scanner offset removed |
|---|---|---|---|
| Diana | 0.70 | 0.71 | 0.69 |
| Clara | 0.69 | 0.71 | 0.68 |
| Albert | 0.64 | 0.61 | 0.64 |
| Bob 1-8 | 0.60 | 0.61 | 0.60 |
| Bob 19-26 | 0.61 | 0.61 | 0.61 |

- Correlation over the 40 files: 0.94 with the heights alone, 1.00 with the offset removed. The 1.00 is no independent
  proof: scale and offset come from one joint fit that makes error signal and heights agree.
- Independent of the error signal (heights alone): Diana and Clara have less lag than Albert and Bob. Not independent:
  Albert ahead of Bob, which needs the fitted offset (Albert 0.42 px, the largest).
- File by file inside a run, lag error in nm with the unscaled error signal: 0.99 Albert, 0.94 Clara, 0.95 Diana, but 0.48
  and -0.60 in the two Bob runs, whose grades hardly differ between files. 8 files per run.

**What makes the group order hold.** Diana and Clara ahead of Albert and Bob: lag, seen in both signals. Diana ahead of
Clara: noise (0.81 against 0.75), their lag is about equal. Albert against Bob: not settled. No labels confirm any of it.

**`copilot/quality/line_level.py`** is used by `results/track_q/levelling_test.py` only. Line wander in the report card is
`line_common_rms_nm` in `metrics.py` (what the line means of both passes share); the `line_level` function in `nhf.py` subtracts
the line mean and is other code with the same name; the repeat check uses the line median (`repeat.level`). Tested in a copy
of the repo without the file: self-checks of `metrics`, `score`, `repeat`, `segments`, `placeholder`, `nhf` pass, the report card table is
identical. Only `levelling_test.py` breaks; leave it out of the public repo too.

### Simulated repeat scans over many settings (night job, 2026-12-15, 23:12 to 23:25)
**Simulation. Numbers from the job's own report and rows, not independently rerun.** `copilot.quality.repeat_bench`, 20
seeds, 3840 pairs, 0 failed, 13 min, PC Nick at 230aa9f. Each pair: one spot scanned twice with the same settings and new
noise. Agreement: 1 = identical. "Off" = size of prediction minus measured agreement over all detail sizes; "rank" =
Spearman rho of the two per pair (says little where marked *, the measured agreement spans 0.07 or less).

| Sample, what changes | Pairs | Off, median | Off, worst tenth from | Rank | Mean agreement, measured / with the truth |
|---|---|---|---|---|---|
| silicon, noise x gain x speed | 1600 | 0.006 | 0.067 | 0.98 | 0.77 / 0.77 |
| silicon, vibration 50.3 Hz | 80 | 0.003 | 0.065 | 0.46 | 0.80 / 0.85 |
| silicon, vibration locked to the line rate | 80 | 0.009 | 0.280 | 0.90 | 0.74 / 0.74 |
| silicon, line wander | 60 | 0.002 | 0.018 | 0.27 * | 0.86 / 0.89 |
| silicon, tip radius | 100 | 0.002 | 0.019 | 0.96 | 0.80 / 0.84 |
| **structured, noise x gain x speed** | 1600 | 0.013 | **0.480** | **0.54** | **0.98 / 0.78** |
| structured, vibration 50.3 Hz | 80 | 0.001 | 0.117 | 0.49 | 0.96 / 0.96 |
| structured, vibration locked | 80 | 0.001 | 0.050 | 0.38 * | 0.99 / 0.98 |
| structured, line wander | 60 | 0.003 | 0.065 | 0.97 | 0.83 / 0.87 |
| structured, tip radius | 100 | 0.001 | 0.045 | 0.38 * | 0.99 / 0.98 |

**Where the structured sample fails** (`results/track_q/structured_misses.png`, script `structured_misses.py` beside it):
- Slow feedback with fast scanning, as guessed. Gain 500 or 1400 at 4 or 8 lines per second is a quarter of the pairs
  and holds 79 % of the worst tenth. By gain 500 / 1400 / 4000 / 8000: 70 / 27 / 4 / 0.1 %. By speed 1 / 2 / 4 / 8 lines
  per second: 4 / 14 / 30 / 52 %. Sensor noise plays no part (18 to 21 % at each of the five levels).
- The prediction is too pessimistic about the repeat in 99.8 % of the worst tenth. Worst setting (gain 500, 8 lines per
  second): repeat 0.92, predicted 0.44, truth 0.24. So it is still too optimistic about the truth.
- 88 % of the worst tenth lies in scans where the tip is off the surface in more than 1 % of the pixels (39 % of all
  scans). Likely reason (inference): the two passes then lose the surface on opposite sides of a step, so they disagree,
  while a second scan repeats the same error.

**Repeating is not being right.** Two scans can share the error of a slow loop. Equal averages on the silicon grid do not
show the opposite: noise lowers scan against scan more than scan against truth, and can hide a shared error.

**Can be said:** on simulated silicon the one-scan prediction follows the repeat scan over wide ranges of noise, gain, speed and
tip radius, which supports the real-silicon result. **Cannot be said:** that it works for any sample or setting, that
vibration locked to the line rate is recognised, or that detail which repeats is the true surface. Say "repeatable
detail", not "true detail", and show the lag grade beside it.

### Report card of the 40 real files (2026-12-15, about 22:30; the must-have for the Nanosurf award)
`results/track_q/report_card.png` and `.csv`, made by `report_card.py` there (under a minute). Medians per run:

| Run (8 files each) | Noise grade | Lag grade | Both | Smallest trusted detail, predicted / measured nm | Line wander nm (shown only) |
|---|---|---|---|---|---|
| Diana | 0.81 | 0.70 | 0.67 | 4.6 / 4.6 | 0.24 |
| Clara | 0.75 | 0.69 | 0.64 | 5.7 / 6.0 | 0.30 |
| Albert | 0.74 | 0.64 | 0.60 | 6.0 / 6.2 | 0.37 |
| Bob 1-8 | 0.83 | 0.60 | 0.59 | 4.6 / 4.7 | 0.19 |
| Bob 19-26 | 0.76 | 0.61 | 0.58 | 4.6 / 4.6 | 0.48 |

- Lag limits every one of the 40 scans more than noise does. All pass the raw-data check. The tip is not assessed.
- The trusted detail predicted from one scan is 0.91 to 1.03 times the measured one (39 files; Bob_B_7 has no usable repeat).
  **Corrected reading (2026-12-16):** only 16 files (Clara, Albert) test this, median 0.96. In the other 24 (Diana, Bob) the
  prediction sits at 4.583 nm, the finest value the method can report at 2 nm per pixel; read it as "at most 4.6 nm". The
  repeat scans gave at most 4.6 to 4.9 nm there. Quote the 16 files, not "39 of 40". The comparison per detail size (next
  section) is not affected by this limit.
- Stated limits: the lag grade rests on the fitted scale of the error signal; no labels confirm the order; all files
  were taken with nearly the same settings.

### Signal against noise on the real data (user direction 2026-12-15: this is the core of 1.12)
The real files have no quality label. **An independent repeat scan is the label:** Nanosurf scanned each spot 2 to 3
times; what is on the sample returns, noise does not. Code: `copilot/quality/repeat.py` (self-check passes),
figure `results/track_q/repeat_figure.png`. Plan reviewed by a Fable subagent as advisor. 35 pairs, all 40 files.

**The images are mostly structure, not noise, down to about 5 to 6 nm detail.** After lines are levelled, lag is undone
and drift is matched, 33 of 35 pairs correlate at 0.94 to 0.98. In 2 pairs (Bob_B_7) the matching failed.

| Detail size | 20-28 nm | 11-13 nm | 7.5-9 nm | 6-7.5 nm | 5-6 nm | 4.2-5 nm |
|---|---|---|---|---|---|---|
| Albert | 0.97 | 0.92 | 0.81 | 0.61 | 0.29 | 0.11 |
| Bob 1-8 | 0.98 | 0.97 | 0.92 | 0.83 | 0.67 | 0.44 |
| Bob 19-26 | 0.99 | 0.97 | 0.93 | 0.84 | 0.73 | 0.52 |
| Clara | 0.97 | 0.95 | 0.84 | 0.65 | 0.38 | 0.16 |
| Diana | 0.99 | 0.97 | 0.93 | 0.87 | 0.73 | 0.51 |

- Controls: different spots through the same pipeline (40 pairs) at most 0.08 below 11 nm, 0.20 in the coarsest band;
  second scan rotated by 180 degrees at most 0.11 below 13 nm, 0.41 in the coarse bands. The drift is fitted on structure
  coarser than 30 nm only, so the fine bands are not fitted.
- Why they look noisy: in the raw image line wander (0.33 nm disagreement per scan) is larger than the structure (0.18 nm).
- Forward against backward without correction understates the structure, because the lag moves them in opposite
  directions. With the phase removed, one pass against the other gives the same curve as the same pass in two scans.
- **One scan predicts the result of the repeat:** median deviation 0.00 to 0.02 above 7.5 nm, 0.03 to 0.08 below (reads high
  there; part of it may be leftover misalignment of 0.2 px). No fitted constant.
- **Cleaning brings a scan closer to the other scan** (rms difference, median of 66 comparisons): forward only 113 pm,
  plain mean 70.5, lag undone 65.3, plus weighting by the predicted agreement 61.9. Gaussian 1 px 88 and median 3x3
  83 are worse than the plain mean. The judge scan is noisy itself, so these numbers contain its noise.
- Limit: what returns is not proven to be the true surface. Tip broadening, damping by the loop and scanner distortion
  return too, and a blunt tip gives smoother, better repeating images. The tip part stays necessary.
- Noise and lag are shown separately since 2026-12-15 (`noise_grade`, `lag_grade` in `quality_score`; `within` is
  unchanged). Medians noise / lag: Bob 1-8 0.83 / 0.60, Diana 0.81 / 0.70, Bob 19-26 0.76 / 0.61, Clara 0.75 / 0.69,
  Albert 0.74 / 0.64. Bob 1-8 has the least noise and the most lag; the single grade hid that.

**Page since 21:05:** one layout only (the discarded layouts a to e are in the git history). One bump: heights in their measured proportion, the width marks the smallest reliable detail. The factor 0.7 is
in the caption and not drawn, because the heights are totals over all widths. Corrected scale paragraph (users, 19:00) is in the short and long form.

### Contact rule with the strip matched to the resonance: replaces the fixed strip (2026-12-16, 18:12, simulation)
`matched_lost` in `copilot/quality/tune_variants.py` (option `contact="matched"`). Strip speed: pixels per second = 1.8 x resonance. Limits set on seeds 3 and 4, code committed (`d87f394`) before the checks.

| 90 simulated scanners, unused seeds 951, 952, 12,960 scans | Fixed strip: missed / good rejected | Matched strip |
|---|---|---|
| all | 10.2 % / 15.5 % | **3.9 % / 5.7 %** |
| silicon, usual noise / 3 x noise (missed) | 17 % / 44 % | 2 % / 22 % |
| microstructure (good rejected) | 44 % | 7 % |
| resonance 30 kHz (missed) | 28 % | 9 % |

- **Loop, unused seeds 941-948** (`results/track_q/matched_loop.txt`): missed 2 of 1473 (fixed strip 23), good rejected 87 of 2127 (73). Accepted numbers reproduced from the default settings: 1.40 / 2.78 / 2.29, no
  chosen setting loses contact. Third independent repeat of these numbers.
- **Cause of the rejected microstructure scans:** the regular pattern of the sample (one repeat per 30 px) was taken for a vibration line. The matched rule looks only where the resonance must appear
  (0.36 to 0.5 cycles per pixel) and asks for a size of at least 0.1 of the setpoint.
- **What is left:** silicon at 3 x noise and strongly damped scanners: the vibration is smaller than the sensor noise of one pixel. Near the stability limit the vibration grows gradually, with and without loss of contact:
  a lower limit finds more bad scans and rejects more good ones (tried: 12.5 % missed on noisy silicon at 14 % rejected). Half of the rejected good scans lose contact in 0.5 to 1 % of the pixels, just below the limit.
  Next gain would need a signal faster than one value per pixel. A longer strip was not tried.
- Practical: 22.5 Hz at 10 kHz and 400 px, above the 20 Hz of track B; more pixels per line make it slower (17.6 Hz at 512 px).

**Height of the structure per width (18:05, five real files):** tallest at about 15 to 25 nm, lower on both sides. The sentence "wide bumps are tall and fine detail is low" in the 1.12 paragraph is wrong for these
scans; replacement proposed to the users. Page layout f (design brief of the supervisor) draws both bumps equally tall.

### Variants of the loop: contact from recorded signals, staged search (2026-12-16, simulation, unused seeds 911-918)
`copilot/quality/tune_variants.py` (self-check passes), `results/track_q/variants_report.py`, `.txt`, `.csv`. Rules set on seeds 1-4, code committed (`9ffb978`) before the
run on 911-918. 8 surfaces per sample type.

**Lost contact from the recorded error signal and the known setpoint, without the simulator's flag.** Random settings, 3600 scans:

| | Missed (over 1 % of the pixels lost) | False alarm |
|---|---|---|
| scan alone | 146 of 1580 | 67 of 2020 |
| scan and test strip | **35 of 1580** | **83 of 2020** |

- Two mechanisms. Long flights: the error sits near minus the setpoint. Ringing of the loop: many bounces per pixel, hidden by the pixel mean; what is left has the
  statistic of a vibration instead of noise (90 % value over median of the second differences: noise 2.44, vibration 1.40) or is a sharp line in the spectrum.
- On slow scans the pixel mean erases the ringing. It depends on the gains and not on the speed, so a strip of 100 lines at 8 Hz (13 s) with the same gains shows it.
- **In the loop: the same result as with the simulator's flag** from the default settings (24 of 24 searches, 1 of 841 calls wrong), no chosen setting loses contact in any of
  the 96 searches with this rule. Without the strip (development seeds) 2 of 4 searches from the bad start chose a setting that loses contact.
- False alarms on the 40 real files: none (statistic 2.47 to 2.51, limit 2.41; line 1.1 to 1.2, limit 40; scans alone, no strip). They are WaveMode scans without known contact loss: no proof.
- Limits: simulated contact mode only. The strip speed suits a resonance of 10 kHz and 400 px per line (16 Hz worked less well), not tested for other scanners.

**On other scanners (`results/track_q/scanner_check.py`, `.txt`, 17:05): the rule does not carry over unchanged.** 90 simulated scanners (resonance 3 to 30 kHz, damping 0.05 to 0.3, 256 to
1024 px per line, sensor noise x 1 and x 3), 25,920 scans. Numbers for the seeds for checking (921, 922), scan and test strip at 8 Hz:

| Sample | Missed, usual noise | Missed, 3 x noise | False alarm, usual noise |
|---|---|---|---|
| silicon | 16 % | 46 % | 1 % |
| microstructure | 2 % | 4 % | 17 % |
| spikes | 0.4 % | 2 % | 4 % |

- Missed more often at high resonance: 2 % at 3 and 5 kHz, 5 % at 10 kHz, 24 % at 30 kHz (all samples, both noise levels).
- **Better strip speed:** pixels per second = 1.8 x resonance (chosen on seeds 1 and 2): missed 5.2 % instead of 9.8 % overall, silicon with usual noise 4 % instead of 16 %. At 10 kHz and 400 px
  that is 22.5 Hz, above the 20 Hz of track B. Not built in.
- **False alarms on microstructure at 1024 px: 42 %** of the good scans, from the rule for the scan itself, not from the strip. Cause not investigated (guess: the limit for the spectral line). The loop would
  then reject good settings, not accept bad ones.

**Staged search** (gain and speed first, then P gain and setpoint), times faster than the default:

| Start | Version | silicon | microstructure | spikes | Scans |
|---|---|---|---|---|---|
| default | as reported | 1.40 | 2.78 | 2.29 | 33 to 38 |
| default | staged | 1.34 | 2.90 | 2.79 | 54 to 56 |
| bad start | as reported | 1.40 | 2.78 | 0.78 | 37 to 52 |
| bad start | staged | 1.29 | 2.90 | 2.79 | 63 |
| | best possible | 1.40 | 2.90 | 2.79 | |

- True error never above the default by more than 1 %. The loop as reported gives on these seeds the same numbers as on 901-908: an independent repeat.
- The gain of the staged search is the bad start on spikes (it halves the speed first until a scan meets the goal). It loses a little on silicon and needs about 50 % more scans.
- **Recommendation: keep the accepted numbers** (1.4 to 2.8); staged would read 1.3 to 2.9. Use the staged search only where the start settings may be poor.

### Error budget in lateral size, and a bound on the tip (2026-12-16 about 17:00, asked for by the users)
`copilot/quality/lateral.py` (self-check passes), page `--variant d`, `results/track_q/report_page_example_d.png`. Users prefer length scales to 0-100 scores; they choose the layout.

**Idea.** At each size along the scan line the structure has a height and so has each error. The limit is where the mean square error reaches half of the mean square structure (for
the feedback the usual -3 dB bandwidth). Each error alone, then noise and feedback together. Size = one period, bump to bump.
- **Against the truth, simulated silicon, 72 scans, 3 loop models:** noise 1.00, feedback 0.85 to 0.98, both 0.88 to 0.98 (medians per model); single scans 0.74 to 1.19. It tends to read too fine.
- **40 real files, medians in nm:**

| Run | Noise alone | Feedback alone | Both | Feedback from heights alone | Repeatable detail (older number) |
|---|---|---|---|---|---|
| Diana | 4.3 | 9.7 | 11.0 | 9.3 | 4.6 |
| Clara | 5.6 | 12.4 | 14.5 | 10.9 | 5.7 |
| Albert | 4.9 | 20.9 | 22.9 | 25.5 | 6.0 |
| Bob 19-26 | at most 4.0 | 21.6 | 22.8 | 21.1 | 4.6 |
| Bob 1-8 | at most 4.0 | 23.6 | 25.0 | 22.1 | 4.6 |

- An error factor 10 % off moves the feedback and the combined size by about 10 %.
- **The 5 to 6 nm of the text count the noise only:** a second scan repeats the error of a slow loop. "Repeatable" is right, "reliable" would not be. The reliable size is 11 to 25 nm.

**Tip on real files.** An image made with a tip does not change when it is opened with that tip or a sharper one. Each candidate radius is compared with an image this tip could have made plus
this scan's own noise. Simulation, seeds not used for the rule: 960 scans, tips 5 to 85 nm, **no bound below the true radius**. All 40 real files: **radius at most 40 nm** (data sheet: 10 nm), which would limit the
detail to about 14 nm at most. A sharper tip cannot be told apart: only the last half nanometre touches, and there a 10 nm tip is 3 nm wide, about 1.5 pixels.
- Limits: round tips, rough silicon, 2 nm pixels, structure below 1 nm rms; elsewhere the page says "not judged". Radii below 40 nm were tried and wrong (single pixels decide). On surfaces finer than
  3.7 nm correlation length the size for the tip does not hold. For Diana and Clara the tip may limit as much as the feedback.

### One page for a single `.nhf` file (2026-12-16, asked for by the supervisor)
`conda run -n microhack python -I copilot/quality/report_page.py scan.nhf [page.png]`, 2 to 3 s; example `results/track_q/report_page_example.png`
(Clara_B_3). **Redesigned for outsiders (users, 15:00):** image with scale bar, two sliders from poor to perfect, the smallest repeatable detail as one number, one
sentence on what to change; all other numbers only in the terminal. `--variant b` (`report_page_example_b.png`) also magnifies a square that shows the detail size. Values unchanged. `--variant c`: structure, noise and feedback lag in nm as bars.
- **How far the nm values can be off on a single real file (40 files):** noise against the difference of two aligned repeat scans: median 1.02, range 0.88 to 1.57 (highest in Bob 19-26, there
  about 1.4). Feedback lag against the value from the heights alone: median 1.06, range 0.81 to 1.19. Structure against the heights alone: 0.93 to 1.03. Own error factor against the median of the run: 0.92 to 1.03.
  No independent truth exists for lag; in simulation it was right to about 10 %. So: about 20 % for lag and for most noise values, two digits on the page.

- Needs no other file: the error factor is fitted from the scan itself, where the report card takes the median of a run.
- **Shift against the report card, 40 files:** lag grade median 0.0025, 95 % below 0.007, largest +0.014 (Diana_C_7, 0.713). Noise grade at most 0.002. Detail
  equal, smoothing check equal, lag is named as the limit in all 40. The two tiers stay apart: Diana and Clara 0.681 to 0.713, Albert and Bob 0.600 to 0.648.
- Smoothing check on single files: 40 of 40 recognised after 1 px smoothing in both directions, none as recorded.
- **Failed first:** smoothing spoils the fit of the error factor; the fallback to heights alone then skipped the smoothing check, so a smoothed scan
  got a normal page. The check does not depend on the factor and now runs before the fit.
- Not plausible fits (factor outside 0.2 to 2, residual above 0.3; limits set by hand, the files lie at 0.50 to 0.82 and up to 0.10) fall back to the heights
  and the page says so. **Tested on this data set and on simulated scans only;** other modes, pixel and image sizes are untested on real files.
- Self-check without data: `--check`; with the 40 files: `--check <folder>`.

### Optimisation loop: final report (2026-12-16, simulation, unused seeds 901-908)
`results/track_q/tune_report.txt`, `.csv`, `.png`; 8 surfaces per sample type, medians. Goal: the fastest scan whose error is not above that of the
default settings. Best possible: the fastest setting whose TRUE error is at most 2 % above the default's.

| Sample | Default Ki / Hz | Chosen Ki / Hz / P gain / setpoint nm | Best possible Ki / Hz / P gain | Faster: chosen / possible | True error over default (highest) | Scans |
|---|---|---|---|---|---|---|
| silicon | 1400 / 2.00 | 2800 / 2.83 / 0.10 / 5 | 2927 / 2.83 / 0.10 | 1.40 / 1.40 | 1.00 (1.00) | 35 |
| microstructure | 4000 / 1.00 | 12338 / 2.83 / 0 / 5 | 12338 / 3.08 / 0 | 2.78 / 3.02 | 0.92 (0.94) | 33 |
| spikes | 4000 / 3.00 | 9514 / 7.14 / 0.09 / 5 | 12338 / 8.49 / 0 | 2.29 / 2.69 | 0.99 (0.99) | 38 |

Default P gain 0 and setpoint 5 nm everywhere. The goal was met in 24 of 24 runs.

**Which settings matter: two do, two hardly do.** Times faster than the default:

| Tuned settings | silicon | microstructure | spikes |
|---|---|---|---|
| speed only | 1.00 | 1.00 | 1.00 |
| gain + speed | 1.29 | 2.78 | 2.69 |
| gain + speed + P gain | 1.40 | 2.78 | **2.29** |
| gain + speed + setpoint | 1.29 | 2.78 | 2.69 |
| all four | 1.40 | 2.78 | **2.29** |

- P gain gains one search step on silicon and **costs one on spikes**: the search ends at a small P gain and a lower
  gain (likely a local optimum, not checked). The setpoint changes nothing. Gain and speed alone need 19 or 20 scans instead of 33 to 38.

**Our score against the plain forward/backward difference as the reward** (times faster / true error over default):

| Start | Reward | silicon | microstructure | spikes |
|---|---|---|---|---|
| default settings | score | 1.40 / 1.00 | 2.78 / 0.92 | 2.29 / 0.99 |
| default settings | plain difference | 1.40 / 1.01 | 3.02 / 0.99 (2.35 in 3 of 8) | 2.29 / 0.99 |
| bad start | score | 1.40 / 1.00 | 2.78 / 0.92 | **0.78** / 0.97 (2.29 in 1 of 8) |
| bad start | plain difference | **12.4 / 2.11, reported as met** | 3.02 / 0.99 | not met in 8 of 8 (6.5 times the error) |

Bad start: a quarter of the default gain (silicon 500, the lower limit of the search) at 8 times the default speed, with the goal of the default scan.
- From sensible settings the two rewards are equally good. The score is the better one from a bad start on silicon (the plain difference
  accepts a flattened image without a warning) and on spikes (the plain difference finds nothing valid, but says so).
- The score does not rescue everything: from the bad start on spikes it keeps the error but ends slower than the default in 7 of 8.

**Limits**
- Contact loss comes from the simulator; as a rule on an instrument it is untested. The score sees neither an oscillating loop nor force nor tip wear.
- On microstructures the chosen gain lies 2 % below the stability limit of the simulated scanner (12600). The default settings are cautious,
  part of the gain in speed is that caution.
- The 8 surfaces of a type come from one generator and mostly give the same step of the search: read them as a repeat check, not as 8 different samples.
- **Cost of the search** (`tune_cost.py`): won back after 98 (silicon), 22 (microstructure), 35 (spikes) further scans with the same settings.
- **Speed (asked by the supervisor, track B needs less than 20 Hz):** from the default settings the highest chosen rate is 7.14 Hz (gain + speed only: 8.49), the
  highest tried 12 Hz. From other start settings nothing holds it below 20: the range goes to 32 Hz. A cap goes in through the argument `params`, no code change:
  `params=dict(PARAMS, line_rate_hz=Param(0.5, 20.0))`.
- The result names `met`: if False, no setting reached the goal and `best` must not be used.
- Setpoint limited to 10 nm, twice the default, because the score sees neither force nor tip wear.

### Noise, lag and tip value one by one against the truth (2026-12-16, simulation, question from track B)
`results/track_q/noise_lag_truth.py`, 8 seeds, medians in nm, estimate / truth:

| Sample, settings | Noise | Lag |
|---|---|---|
| silicon, Ki 1400, 2 Hz, usual noise | 0.062 / 0.057 | 0.073 / 0.073 |
| silicon, a quarter of the noise | 0.031 / 0.020 | 0.072 / 0.073 |
| silicon, 0.5 Hz | 0.067 / 0.046 | 0.022 / 0.022 |
| microstructure, 1 Hz | 0.031 / 0.025 | 0.144 / 0.146 |
| spikes, 1 / 3 / 9 Hz | 0.027 / 0.025, 0.031 / 0.026, 0.052 / 0.025 | 0.071 / 0.077, 0.205 / 0.219, 0.505 / 0.545 |

- The lag value is right to about 10 %. The noise value reads high when noise is small, on slow scans, and at edges scanned fast.
- **"Lag costs more than noise" is safe in this respect:** in no case here does the estimate name lag the larger part where the truth does not. The
  opposite error occurs (silicon, Ki 4000, a quarter of the noise: 8 of 8).
- With the speed planner track B found the noise value at 0.07 to 0.14 nm where 0.03 is true; the panel uses track B's own noise
  value (`copilot/mcp/budget.py`). `noise_grade` is unchanged: at such edges lag is several times larger and is named first.
- **Tip value reads low** with two reference surfaces: 2.25 nm against 2.69 on the scanned surface (true tip, 2 to 15 nm, spikes); with 12
  references 2.60. The grade hardly changes (0.416, 0.436, true 0.438). Track B's own table: `results/track_b/error_budget_600_623.txt`.

### Score as a reward for choosing scan settings (2026-12-16, simulation)
Full sweep rerun with the current code (4215 scans, rows on PC Nick in `q_bench/full_pixelmean`), read by `results/track_q/reward_check.py`:
8 integral gains x 6 line rates, 35 groups (5 seeds x 7 noise levels) per sample class. The reward picks one setting per group.

| Reward | Silicon: rank, median / worst | Silicon: true error of the pick over the best, median / 95 % / worst | Structured: best setting picked |
|---|---|---|---|
| **`within_error_nm`** | 0.99 / 0.98 | 1.00 / 1.37 / 1.43 | 35 of 35 |
| error over structure (the grade) | 0.99 / 0.96 | 1.00 / 1.37 / 1.43 | 35 of 35 |
| heights only | 0.99 / 0.67 | 1.21 / 2.12 / 2.12 | 35 of 35 |
| forward minus backward | 0.37 / 0.29 | 1.18 / 3.67 / 3.67 | 35 of 35 |

- With the speed fixed, `within_error_nm` finds a gain within 1 % of the best in at least 95 % of the silicon cases and the best one in all 210 structured ones.
- **The structured result is an easy test:** the best setting is always the corner, highest gain and slowest scan. Without a cost for time every
  search ends at the slowest scan, or near it. So the reward needs a time term or a fixed scan time.
- **Where it errs:** (1) quiet silicon at slow scans: it reads too high (0.081 against 0.066 nm at 0.5 Hz) and can pick a faster scan than the best
  one. Likely reason (inference): offsets between the passes count as noise, levelling removes them from the truth. (2) Contact
  lost in more than 1 % of the pixels, structured: it reads too low (median 0.85 of the truth, down to 0.57). (3) It does not see an oscillating
  loop: P gain 0.3 loses contact in 20 % of the pixels while the height error hardly changes (0.170 against 0.169 nm).
- P gain alone changes the error by at most 8 % on silicon and not at all on structured samples: little to optimise.
- Setpoint: no effect until the tip loses contact (table further down). Force and tip wear are not in the score.
- Time: 0.38 s simulation and 0.16 s score for 500 x 500 px (median).

### Warning for a line that does not fit its neighbours (2026-12-16)
`copilot/quality/line_check.py`, no effect on any grade. Simulation, 24 scans of 512 lines per case, seeds 201-224, not used for the levels:
no false warning in 96 scans (silicon, microstructure, spikes, spikes with a tip change from 2 to 15 nm). Faults added to both passes of one line,
found of 192, sizes 0.5 / 1 / 2 times the structure's rms height:

| | whole line shifted | 30 % of the line shifted |
|---|---|---|
| silicon | 3 / 25 / 134 | 0 / 0 / 192 |
| microstructure | 192 / 192 / 192 | 81 / 164 / 192 |
| spikes | 192 / 192 / 192 | 125 / 157 / 191 |

- 40 Nanosurf files (`results/track_q/line_check_real.py`): 2 of 20,000 lines, Albert_C_7 line 272 and Clara_A_2 line 220, the same jump in both
  passes (0.21 and about 0.28 nm). No label says whether they are faults.
- Not seen: faults two or more lines long. Double tips and debris were not tested.
- Failed first: scaling by the median of earlier lines gave dozens of false warnings per scan.

### Tip grade with the final alarm `model_v3` (2026-12-16, simulation)
Same 100 scans and same code for all three alarms, each at its own level. Seeds from 40 million on; track A's training, level
and choice lists use other seeds. Control: `model_v1` with today's code gives the stored table file byte for byte, so the
differences come from the alarm alone. 20 scans per kind; cells are `model_v1` / `model_v2` / `model_v3`.

| Damage | Noticed | Delay, median lines | Shown | Too good by more than 0.1, of those shown | Grade off, median |
|---|---|---|---|---|---|
| none | 0 / 0 / 0 | - | 16 / 16 / 16 | 0 / 0 / 0 | 0.00 / 0.00 / 0.00 |
| gradual blunting | 19 / 19 / 19 | 103 / 101 / 95 | 14 / 13 / 14 | 4 / 4 / 4 | 0.09 / 0.09 / 0.09 |
| fracture | 19 / 19 / 19 | 15 / 10 / 7 | 11 / 12 / 13 | 7 / 8 / 8 | 0.16 / 0.17 / 0.16 |
| double tip | 11 / 13 / 13 | 26 / 21 / 21 | 14 / 13 / 13 | 7 / 6 / 6 | 0.15 / 0.10 / 0.07 |
| debris | 20 / 19 / 20 | 5 / 4 / 1.5 | 9 / 9 / 9 | 8 / 7 / 8 | 0.23 / 0.23 / 0.26 |
| **all 80 damaged** | 69 / 70 / 71 | 26 / 16 / 10 | 48 / 47 / 49 | **26 / 25 / 26** | 0.15 / 0.15 / 0.15 |

- **Faster:** in the 69 damaged scans noticed by both v1 and v3 the median delay falls from 26 to 10 lines (v2 to v3: 13 to 10).
- **Not shown to find more:** 2 more scans than v1 (p 0.5). False events in the 20 undamaged scans: 1 with each alarm; with v3 that
  scan also gets a tip grade more than 0.1 too low.
- **The tip grade is not better:** too good in 26 of 49 shown cases. A better alarm does not change
  that; the likely limit (inference) is the tracker's round radius. The rule stays: tip grade claimed with the true tip only.

**12 scans with two changes** (track A's own test function, so no independent test), v1 -> v3:
- First change (line 300) found within 11 lines: 6 -> 8 scans. The other four: 27, 99, 202 and 424 lines late (v1: 48 to 462).
- Second change (line 700): within 39 lines 7 -> 7; 115 to 251 lines late 3 -> 4 (v1: 111 to 240); not found separately 2 -> 1.
- Last grade within 0.05 of the true one: 11 of 12 -> 12 of 12. Extra events: 1 scan with each.

Tables on PC Nick: `tip_damage_own_final_v1.csv`, `_v2`, `_v3` in the `q_bench` folder.

### Tip grade for other damage, own scan list (2026-12-16; old alarm `model_v1`, baseline for the final alarm)
**Why a new list:** track A uses the list `tune` to choose between alarms (reading of `Hack_Supervisor`, track A may correct it),
so the table below is no independent test of a retrained alarm. `results/track_q/tip_damage.py` now uses 100 scans made by
the same rule with seeds from 40 million on, found nowhere else in the code. Same content as the table below, simulation:

| Damage | True tip grade, median | Noticed | Delay, median lines | Shown | Too good by more than 0.1, of those shown | Grade off, median |
|---|---|---|---|---|---|---|
| none | 1.00 | 0 of 20 | - | 16 | 0 | 0.00 |
| gradual blunting | 0.64 | 19 | 103 | 14 | 4 | 0.09 |
| fracture | 0.58 | 19 | 15 | 11 | 7 | 0.16 |
| double tip | 0.78 | 11 | 26 | 14 | 7 | 0.15 |
| debris | 0.51 | 20 | 5 | 9 | 8 | 0.23 |

- One false event in the 20 undamaged scans. Same conclusion as below: the grade with the tracker's tip is often too good.
- Check of the changed script: with the option `tune` and `model_v1` it reproduces the stored table file exactly.
- Done since: the same with track A's final alarm, section above. The 12 two-change
  scans (`two_change_scans.py`) come from the tracker's own test function, so they are no independent test either.

### Tip grade for other damage (100 simulated scans of track A's `tune` list, 20 per class)
Rerun with track A's changed tracker (4107cb6). "Shown": a grade was given; in the other scans it was withheld.

| Damage | True tip grade, median | Noticed | Delay, median lines | Shown | Too good by more than 0.1, of those shown | Grade off, median |
|---|---|---|---|---|---|---|
| none | 1.00 | 0 of 20 | - | 15 | 0 | 0.00 |
| gradual blunting | 0.59 | 17 | 87 | 12 | 6 | 0.12 |
| fracture | 0.60 | 19 | 33 | 11 | 7 | 0.23 |
| double tip | 0.74 | 13 | 52 | 14 | 10 | 0.16 |
| debris | 0.51 | 19 | 4 | 11 | 11 | 0.20 |

- With the true tip the grade drops for every kind of damage. **With the tracker's tip it is too good in about half or
  more of the shown cases for every kind.** It is close only for abrupt blunting (the two-change test below).
- Gradual blunting got worse with the new tracker (before: off 0.04, too good in 4 of 11). Likely reason (inference):
  the old false later events cut the scan into pieces, so the last piece saw only the latest, bluntest tip; now one
  segment averages over a tip that keeps changing.
- The tracker reports a round radius, which cannot describe a second apex or debris. After such an event show no tip
  grade until a tip shape is available (track T estimates lobes).
- Correction: an earlier version of this table and my report gave "too good" out of 20 scans, which understated it,
  because the withheld scans were counted as fine.
- The delay is accepted by the user (2026-12-15).

### Line wander: `copilot/quality/line_level.py` (code from another project of the user)
Received from session T_OrchNS on the user's request: levels lines from the dominant difference between neighbours
and keeps steps that do not cross the full width. Test, rms error with 0.3 nm line jumps added, 3 seeds, simulation:
mixed microstructure 0.08 nm against 1.6 (line mean) and 3.6 (line median); flat silicon 0.12 for all three. On the real
silicon pairs it is slightly worse than the median (0.052 against 0.046 nm). So: median on flat samples, this code on
structured ones. 
Update 2026-12-17: The clearance was decided later. It is now fully cleared (publishing round, answer 15).

Updated: 2026-12-15 about 18:55 (session `Nick-Q-Quality`, PC Nick).

Q1a and Q1b done and filed. **Q1c: done-check met.** The code is in `copilot/quality/`; the track session reran
the self-checks of `metrics.py`, `placeholder.py` and `nhf.py` (all print "all checks passed") and the small sweep
from scratch (212 scans, 30 s with 4 workers, no failures).

Commands, from the repo root (`<dir>` outside the repo; on PC Nick the folder `q_bench` next to the other external data):
- `conda run -n microhack python -m copilot.quality.metrics` (same for `placeholder`)
- `conda run -n microhack python -I copilot/quality/nhf.py --data <Nanosurf folder>`
- `conda run -n microhack python -m copilot.quality.bench --sweep small --out <dir>`; `--sweep full` is 3750 scans,
  `--budget-min M` limits the time, a stopped sweep resumes, `--no-resume` starts over, `--rank-only` only ranks.

### Results on track B's generators (2026-12-15, 19:05)
The bench now uses track B's silicon preset, microstructure ("mixed") and `dilate_tips`; `gen` in the row key keeps
rows of different generators apart. Sweeps `full` (4215 scans, 440 s with 8 workers) and `attack` (smoothing, 810
scans, 85 s): no failures. Simulation only. The earlier small sweep on placeholders is superseded.

Spearman rho against the true error, full sweep:

| Candidate | silicon, plane removed | silicon, lines levelled | microstructure, plane removed | microstructure, lines levelled |
|---|---|---|---|---|
| `err_est_nm` | 0.99 | 0.24 | 0.76 | 0.76 |
| `err_est_jump_nm` | 0.31 | 0.98 | 0.99 | 0.99 |
| `err_est_nolines_nm` | 0.27 | 0.99 | 0.98 | 0.99 |
| `pair_diff_rms_nm` | 0.43 | 0.75 | 0.97 | 0.98 |
| `pair_corr` | -0.02 | 0.87 | 0.95 | 0.96 |
| `lambda_nm` | 0.17 | 0.94 | 0.88 | 0.89 |

- On silicon the plane-removed error is mostly slow line wander, so only a candidate with that term can follow it.
- **Defect found:** on microstructure `err_est_nm` is off by 22 % (median) and by a factor of 5 at the 90th
  percentile (silicon: 1 % and 5 %). Likely cause: its line term assumes an isotropic surface and counts real
  structure in the line means as error. Without that term the ranking is 0.98-0.99. So the score needs two parts.
- "Mostly noise" is right in 99 % (silicon) and 100 % (microstructure), but 1973 of 2070 silicon scans truly are
  below 1 there, so that number says little.

### The score (Q1d accepted by the user 2026-12-15 about 19:20, with one combined number and the tip added)
Built in `copilot/quality/score.py` (`quality_score`, self-check passes, simulation with the true tip).

**Combination rule (users, 2026-12-15: line wander does not change the grade).** Each combined part becomes r = rms error of the part /
rms height of the structure (both after line levelling) and a grade 1 / (1 + r): 1 is perfect, 0.5 means the error is
as high as the structure. Combined = the worst grade.
- In the worst-of: the error within the lines, and the tip. If no tip estimate is given, the result says so.
- Raw-data check: a gate. If it fails, there is no combined number.
- Line wander is shown but not combined: line levelling removes it, on silicon it would always be the worst part, and
  its estimate reads 6 nm on smooth lines along the scan direction where the true value is about 0.
- `lambda_nm` is shown but not combined: it would mark down a sample that is smooth by nature.
- Heights, not variances: on 20 nm structures a 5 times larger error moves a variance ratio only from 1.000 to 0.999.
- Speed controller: use `within_error_nm`, not the combined number. The tip part does not react to speed, and the
  grade also changes with the tip and the sample.

**Smooth image: sample, settings or tip?** Simulation, 1 seed, 300 x 300 px (the self-check); grades within / tip:

| Case | silicon | lag px | lambda nm | 20 nm lines | lag px | lambda nm |
|---|---|---|---|---|---|---|
| good | 0.71 / 1.00 | 0.15 | 8.9 | 0.99 / 1.00 | 0.07 | 4.0 |
| a: smooth sample | 0.73 / 1.00 | 0.15 | 17.7 | 0.99 / 1.00 | 0.07 | 4.0 |
| b: slow loop (Ki 1200 for 8000) | 0.65 / 1.00 | 1.01 | 14.1 | 0.96 / 1.00 | 0.49 | 5.8 |
| c: blunt tip (80 nm for 10 nm) | 0.65 / 0.58 | 0.16 | 15.1 | 0.95 / 0.53 | 0.06 | 6.3 |

- `lambda_nm` gets longer in b and c, on silicon also in a: it cannot tell them apart. The raw-data check passes in
  a, b and c: it only sees filtering after the scan.
- The within grade cannot tell b from c on silicon either (0.65 in both).
- **b is recognised by the feedback lag** (`lag_px`), which tip and sample hardly change. So b can be told from a and
  c without a tip estimate, as long as the poor setting is a slow loop.
- **a and c can only be told apart by the tip estimate.**
- **Setpoint too low** is seen once the tip loses contact. 60 nm lines with 80 degree walls, 4 Hz, 3 seeds, simulation:

| Ki | Setpoint nm | Out of contact | Estimated / true error nm | Within grade | Lag px |
|---|---|---|---|---|---|
| 8000 | 2 to 20 | 0 % | 0.18 / 0.16 | 0.99 | 0.23 |
| 8000 | 0.2 | 14 % | 4.1 / 4.8 | 0.78 | 5.4 |
| 2000 | 2 | 0.9 % | 0.71 / 0.62 | 0.96 | 0.93 |
| 2000 | 0.5 | 21 % | 7.8 / 8.0 | 0.61 | 11.7 |

  While the tip keeps contact the setpoint changes nothing, as expected. Contact loss raises the lag far more than a
  slow loop does. At 42 % loss (Ki 2000, 0.2 nm) no lag can be fitted any more; the grade is 0.39.

**Tip part (B3).** Reference surfaces of the operator's sample class are imaged with the estimated and with a fresh
tip (10 nm). The tip is an input (`TipParams`), so the true tip, track A's or track T's estimate can be passed. With
the true tip and a different surface of the same class, the result agreed with the real one (variance shares 0.779
against 0.779 on silicon, 0.611 against 0.628 on lines, 40 nm tip). 
**Connection to `TipTracker` (done 2026-12-15, `copilot/quality/segments.py`, self-check passes).** `score_segments`
runs the tracker, cuts the scan at its tip events and scores each segment with that segment's tip. If the tracker
fell back to its fixed radius, the tip grade is withheld. Test: 12 simulated scans of the Auburn emulator with two abrupt
changes (2 nm, then 12 nm at line 300, then 30 nm at line 700), 10 bead and 2 fibre scans, heights only:
(Rerun with the tracker of 4107cb6.)
- Last shown grade: 0.55 to 0.63 against 0.55 to 0.58 with the true tip in 11 of 12 scans, at most 0.05 apart. In one scan
  the grade of the last segment is withheld, and the last one shown is 0.70 against 0.58.
- Middle tip where it was found: 0.70 to 0.83 against 0.67 to 0.73, at most 0.12 apart.
- **The weak point is the event, not the radius.** First change: found within 11 lines in 6 of 12 scans, 48 to 185 lines
  late in 4, more than 300 lines late in 2 (unchanged by the new tracker). Second change: within 31 lines in 7, 111 to
  240 lines late in 3, not found separately in 2. Until the event the old grade is shown. Extra events: 1 in 12 scans.
- Limits: blunting only, no double tip or contamination; mostly beads; reference surfaces from the same generator
  as the sample, so the sample class is taken as known.

Effect of a wrong radius on the tip grade (fresh tip 10 nm; microstructure "mixed", 6 reference surfaces; silicon is
similar):

| True radius | estimate half the true one | correct | estimate twice the true one |
|---|---|---|---|
| 10 nm | 0.75 | 1.00 | 0.71 |
| 20 nm | 1.00 | 0.71 | 0.62 |
| 40 nm | 0.71 | 0.62 | 0.57 |
| 80 nm | 0.62 | 0.57 | 0.54 |

- A clearly blunt tip (40 nm or more) is graded as poor even with a factor 2 error. Near the fresh radius the grade
  is not usable with such an error: a 20 nm tip can look fresh, and a fresh tip worn.
- At 40 nm the grade varies from 0.60 to 0.70 between single reference surfaces: use several.
- A tip estimated sharper than the fresh one costs nothing (fixed 2026-12-15; the half-radius entry of the 10 nm row
  above was computed before and is now 1.00).

### The 40 Nanosurf files ranked (2026-12-15, about 19:55)
`quality_score` without a tip part (no tip estimate for these files). Error channel scaled by the median fitted scale
of its run (`fit_error_scale`; Albert 0.55, Bob 0.81 and 0.74, Clara 0.61, Diana 0.54). Table per file on PC Nick:
`nanosurf_scores.csv` in the bench results folder.

| Session | Within grade | Mean error within lines nm | Height-only grade |
|---|---|---|---|
| Diana | 0.668-0.674 | 0.116 | 0.67-0.69 |
| Clara | 0.629-0.638 | 0.117 | 0.64-0.65 |
| Albert | 0.594-0.606 | 0.135 | 0.58-0.59 |
| Bob 1-8 | 0.590-0.592 | 0.156 | 0.60 |
| Bob 19-26 | 0.577-0.589 | 0.156 | 0.58-0.59 |

- Diana first and Clara second holds in all three variants (scaled, unscaled, height only). The order of Albert and
  Bob does not: it flips without the scale and with heights only.
- The error within the lines is about half as high as the structure in all files. The larger part is feedback lag
  (0.09-0.15 nm), not noise (0.04-0.08 nm), according to this estimate.
- Plausibility: Albert_B_3 (streaks) comes last in its session and Bob_C_22 (stripes) is 39th of 40.
- No labels exist, so the order cannot be verified. Differences within a session are small (below 0.015).

**Cause of the low estimate in WaveMode simulation (found 2026-12-15).** The estimate read 8-9 % below the truth at the
true scale. It is neither the once-per-cycle hold nor sensor noise (track B's test), but the definition of the truth:
the simulator averages the height over each pixel, our truth took the surface at the pixel centre. Against the pixel
mean the ratio is 1.003 and 0.998 (2 seeds); in contact mode 1.02 to 1.06 over Ki 500 to 8000 and three surface
grain sizes, against 0.92 to 1.05 before. The difference is 0.023 nm rms on the silicon preset, a resolution loss that
no setting changes. On microstructure it is 0.03 to 0.13 nm rms because of the edges, which raises the true error by
about 3 % on high relief and about 25 % on 7-8 nm relief (track B's measurement, 2 seeds, not rerun here).
The bench uses the pixel mean as truth since 2026-12-15, about 20:05.

### Full sweep with the corrected truth (current numbers, 2026-12-15 20:05)
Same 4215 scans and identical candidate values, only the truth changed. Scans without smoothing, seeds 1 to 5. "Off" is
|estimate / truth - 1|.

| | Truth | silicon, old | silicon, new | microstructure, old | microstructure, new |
|---|---|---|---|---|---|
| **`err_est_nolines_nm`** (the score's within error) off, median / 90 % | lines levelled | 6 / 13 % | 1 / 16 % | 9 / 25 % | 7 / 14 % |
| rank correlation | lines levelled | 0.990 | 0.991 | 0.995 | 0.998 |
| `err_est_nm` (with line wander) off, median / 90 % | plane removed | 1.5 / 5 % | 0.3 / 1.4 % | 22 / 406 % | 20 / 449 % |
| rank correlation | plane removed | 0.994 | 0.994 | 0.760 | 0.759 |
| `lambda_nm` rank correlation | lines levelled | 0.938 | 0.937 | 0.892 | 0.903 |

- Ranking of the candidates: the first five (silicon) and six (microstructure) keep their order for both truths; further
  down no candidate moves by more than 2 places, no rank correlation changes by more than 0.03.
- On silicon the 90th percentile of the within error got slightly worse (13 to 16 %). Not investigated.
- `err_est_nm` stays unusable on microstructure; this supports keeping line wander out of the combined number.
- Earlier percentages and rank correlations on this page (19:05 section, unseen seeds) use the old truth. The
  smoothing-flag counts do not depend on it.

- **Reproduced on PC Tim** at efe9dff by `Hack_Supervisor` (4215 rows, same metrics version a8cdafee, 2026-12-15): the
  "new" values are quotable.
- **FAIL next to the main score in `ranking.md` is by design.** `err_est_nolines_nm` fails the checks "smooth" and
  "common": smoothing is caught by the separate raw-data check, line offsets are the separate wander number.
- The divide warning from `metrics.py` (line 237, lag fit) was checked: it occurs in 2 of 4215 rows (silicon, Ki 250,
  2 and 8 Hz). The code then falls back to half the measured shift. The main score does not use this fit and is right
  there (0.8 % off); the height-only tracking error is wrong in these two rows (0.5 and 6.5 times the error-channel
  value). `lag_px` is NaN in 395 silicon rows, all with a true signal-to-noise ratio below 0.8, as intended.
  **Fixed 2026-12-15:** a diverging fit now searches the lag on a grid. The two rows give 32.9 and 8.95 px (expected
  32 and 8); 150 other scans are bit-identical; no warning on scans of 12 or 64 lines. The metrics version hash
  changes, the quoted numbers do not.

Rerun: `conda run -n microhack python -m copilot.quality.bench --sweep full --workers 8 --out <new folder outside the
repo>` (568 s on PC Nick).

### Evidence and recommendation given to the user for Q1d
The error estimate tells how many nm a pixel is wrong. It cannot tell when somebody smoothed the image afterwards:
where smoothing made the image truly worse (plane removed), it called the image better in 38 % of the silicon and 10 %
of the microstructure cases of the attack sweep and never worse.

Recommendation:
1. **Score:** `err_est_nolines_nm` (error within the lines, nm), with line wander and jumps as a second number.
2. **Beside it:** `lambda_nm`, the smallest trustworthy detail. It got worse in 100 % / 79 % of those cases, but that
   shows only next to the raw scan, so it cannot serve as a flag for a single file.
3. **Guard:** `raw_ratio` (new). An integral controller moves z by gain x error, so height slope and error must
   match at every detail size; smoothing the heights breaks that. Flag below 0.15: 0 of 4135 raw scans flagged, all
   scans smoothed by 1 px or more caught, smoothing by 0.5 px mostly missed. The threshold was chosen on these same
   sweeps. Nanosurf files: 0.89 to 0.94 in all 40; smoothed by us with 1 px along the fast axis or both, below
   0.001 in all 40. Smoothing across the lines only gives 0.38 to 0.47 and is missed at 0.15.

**Which scans the guard works on.** The guard compares the height image with the feedback error signal recorded in
the same scan, so it works only if the instrument saved that error signal; without it we cannot tell whether an
image was smoothed, but a score from the heights alone (`err_est_h_nm`, `pair_diff_rms_nm`) can still be computed.
- The 40 Nanosurf files meet it: error signal saved in both directions, P = 0.
- The official 3.10 scans do not: they contain trace and retrace heights only. The height-only score has not been
  tested on them, and their simulator has no feedback loop as `afm_sim` has.
- Correction: Kp = 0 is not required, as first stated here. With Kp 0.05 to 0.2 raw scans gave 0.93 to 2.1 and
  scans smoothed by 1 px or more below 0.001 (simulation, 2 seeds, both classes). Higher gains and a derivative
  gain were not tested.

**Independent check of the threshold (frozen 2026-12-15 before the run):** `RAW_RATIO_MIN` = 0.15 in
`copilot/quality/bench.py`, as committed in f08a9e0. It was chosen on seeds 1 to 5. The check runs the sweeps `full`
and `attack` on seeds 6 to 25 only; its numbers are reported here whatever they are, and the threshold stays.
Result (2026-12-15 19:51, seeds 6 to 25 only, sweeps `attack` 3240 and `full` 16860 scans, no failures; the raw and
smoothed scans the two sweeps share are counted once):
- Raw scans flagged: **0 of 16540** (lowest value 0.195).
- Smoothed by 1, 2 or 4 px, caught: **2160 of 2160** (highest value 0.0081).
- Smoothed by 0.5 px, caught: 11 of 720. The check misses light smoothing.
Limit: new seeds, but the same simulator and the same settings as before. Gaussian smoothing only.
The candidate ranking on these seeds agrees with the earlier one: `err_est_nolines_nm` 0.99 / 1.00 (silicon /
microstructure, lines levelled); `err_est_nm` again fails on microstructure (26 % median, factor 5.8 at 90 %).

Design of the main candidate (proposal of this session, to be decided by the bench):
- `err_est_nm`: reference-free estimate of the RMS error of one pass against the true contact surface, as the sum of
  three variances: pass-independent noise, tracking error, common line offsets.
- Noise per fast-axis frequency from the trace/retrace cross-spectrum, N(k) = (P_T + P_R)/2 - |C_TR|. The magnitude
  of the line-averaged cross-spectrum is used, so no sub-pixel registration is needed.
- Tracking error from the cross-spectrum of the two error channels, |C_E(k)|: the tracking error is direction-odd
  and sensor noise averages out. Low gains raise this term, so they cannot win. In `afm_sim`, height + error =
  contact height, so the cross-spectrum of the corrected images gives the true signal power.
- Common line offsets: covariance of the trace and retrace line means, minus what an isotropic surface contributes.
- Common unit `lambda_nm`: the smallest wavelength at which the error power stays below half the signal power. It
  is a ratio per frequency, so smoothing does not improve it.
- Height-only variants (lag from the phase of the cross-spectrum, first-order loop assumed) for data without a
  usable error channel. Comparison baselines: Pearson trace/retrace, Liu-style mismatch, ACF nugget, PSD floor,
  Immerkaer.

Real data (all 40 files, `metrics.analyse`, measured by this session 2026-12-15):
- **The question on the WaveMode error channel is answered: it carries the tracking error.** After line levelling
  trace and retrace errors correlate at -0.69 to -0.82 in the rows checked, once shifted by 1-2 px. The earlier
  +0.48 came from a search for the largest positive correlation.
- **Its scale in nm is below 1 and depends on the session.** `error_gain_fit` is biased by sensor noise (0.62 where
  the truth is 1). A fit on cross-spectra between the passes, with a free scanner offset, gives 0.95-1.01 on
  simulation (contact and WaveMode-like, also with an added 1 px offset) and on the files: Albert 0.53-0.57, Bob
  0.73-0.82, Clara 0.59-0.63, Diana 0.50-0.56. Cause unknown. `tracking_rms_nm` (median 0.19 nm) is too large by
  that factor. The fit is `fit_error_scale` in `copilot/quality/score.py`.
- Pass-independent noise: median 65 pm.
- `line_common_rms_nm` (median 0.35 nm, up to 1.1) dominates `err_est_nm` on real data and is largest in the first
  scans of a series. Inference: slow settling or creep that a plane does not remove. It would rank Diana_A_1 low,
  which looks best otherwise. Q1d has to separate slow bow from line jumps (`line_jump_rms_nm`, median 35 pm) first.

Next steps: see the handoff at the top of this section.

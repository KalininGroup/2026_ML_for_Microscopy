# Lab notebook: challenge 3.8, autonomous corrector alignment

One entry per experiment or decision, in the order they happened. Each entry: the idea and why we tried it, how
we tested it, what came out (numbers), and what we decided, with the reason. Detailed tables are in `LOG.md`;
the current state is in `../STATUS.md`. "E" is the phase error in pi/4 units at 30 mrad; aligned means E <= 2.6.

Standing rules, set early and applied throughout:
- Never use the twin's fixed film, hidden state or seed-keyed answers (`NOTES.md`). Decide on random films or
  held-out seeds, and let the leaderboard seeds 1-10 only confirm.
- Downloaded data is untrusted: read scripts as text, never run them.
- Ask before every paid API run.

---

## Dec 12: dry run

**Flatness-metric search (dry run).** Idea: tune the corrector by Powell search on a Ronchigram flatness metric,
growing the disc by aberration order. Test: TEM-view `corrector-ronch`, 8 seeds. Outcome: median 59, 3 of 8
aligned, about 1,900 images per seed against a 150 budget. Decision: searching is far too image-hungry; read the
aberrations off the image instead.

## Dec 14: a measurement-based corrector

**Pick the challenge.** 62 problems posted. Chose 3.8: a clear score, a corrector half the baseline scores 0 on,
and image analysis as the measurement step. Baseline reproduced: TEM 93.6, corrector 0, leaderboard 46.8.

**Our own copy of the twin's Ronchigram (`ronchsim.py`).** Idea: develop off the twin, on random films. Test:
correlation with the twin on seeds 1 and 2. Outcome: 1.0, 0.4 s per image. Decision: all development on this sim.

**Fixed film found.** The twin builds every Ronchigram from one film (seed 99) and ignores stage moves.
Decision: banned from the method (`NOTES.md`), reported as audit finding 1. This rule later decides exp45.

**Two-image fit (exp01-03).** Idea: the shadow shift between two Ronchigrams at a known defocus step is the
gradient of W, so one linear fit gives every term (Akima & Yoshida 2014). Outcome: full-size aberrations to
7-15% in one shot; fails below a tenth of full size. Decision: coarse stage.

**Closed loop (exp04).** E 127-311 down to 3-10 in 3-4 rounds (6-8 images), then stalls. Decision: need a
fine stage.

**Flatness polish (exp05-07).** Random films mean 28-37. exp07: the metric's minimum sits 13-40 A off the true
A1 zero when coma remains. Decision: a metric is biased by the terms it doesn't see; replace with a measurement.

**First twin score (eval01) and the gap (exp08-09).** Twin 81.8, 9 of 10, about 148 images. Same method on
random films: 40.1 even at 141 images; on the twin's film: 76.5. Decision: the twin's film flatters methods;
judge on random films.

**Sawada fine stage (exp11-13, exp16).** Idea: segment autocorrelation at +-D gives local magnification, hence
second-order terms (Sawada 2008). Outcome: one pair E 7.8 to 2.9; repeated rounds stall at a bias; averaging
over 10 defoci (40-130 nm) gives random films 80.6, 6 of 10; pooling 60 defoci 80.7, 8 of 10. Decision: adopt
10-defocus Sawada. Twin (eval02): **90.9, 10 of 10**. Leftover bias belongs to the film.

**Real data survey.** Bertoni set is simulated; Sawada doesn't transfer to it (exp14, only C3 correlates).
BEACON real HAADF: metric peaks at applied C1 = 0 (exp10). Weizmann 17041454 holds real Ronchigrams (exp19):
shadow moves 16.7 px per probe step, but no Thon rings at 5 counts/px.

**99 A probe box (exp17a).** The twin's Ronchigram repeats every 99 A / D (0.95 correlation at 300 nm).
Audit finding. Consequence: large-defocus methods can't be scored on the twin.

**Lupini local rings (exp15, exp17-18).** Idea: Thon rings in each segment give the local Hessian of W
(Lupini 2010). In a 2048-grid sim (no box): one +-300 nm pair reads every term to 0.1-0.6 units; full loop
**99.2, 10 of 10 with 12 images**, while Sawada falls to 56.6 (its 80.6 leaned on the 99 A box). Decision:
Lupini is the better physics, Sawada stays on the twin leaderboard because the box breaks 300 nm images there.

**Dose (exp20-21).** Lupini 99.2 / 99.3 / 99.1 / 97.1 / 91.8 from noiseless to 5 counts/px, 10 of 10 each.
Per-segment beats a global fit at low dose (94.4 vs 91.8). Decision: per-segment; robust down to the dose of
the real Weizmann frames.

## Dec 15: where Ronchigram tuning breaks

**Calibrated stopping (exp22).** Covariance widened 2x is honest (98% aligned when confident), but it tracks
defocus, not the episode. Decision: no adaptive stop; a fixed schedule does the same.

**All rounds at 400 nm (exp23).** 91.5 vs 94.1 for the 300/350/400 cycle. Decision: keep the cycle.

**Partial coherence (exp24-26).** Idea: real guns have a finite source; the twin ignores it (audit finding 3).
Test: full loop with source size and energy spread. Outcome: at 5 counts/px, 12 / 10 / 1 / 0 / 0 of 12 aligned
at 0 / 0.5 / 1 / 2 / 5 A source sd; 100 counts/px recovers 1 A. The coarse stage breaks first. Real Weizmann
segments show no rings in any of 900 frames (exp25). Decision: the headline becomes "where Ronchigram correction
breaks on a real gun".

**Guards (exp27, exp29).** Revert the coarse stage when rings didn't sharpen. v2 never worse than the start at
2 and 5 A, but cost aligned runs at 0.5 A (1 vs 10 of 12). Decision: guard v3 kept for the loop, not the
leaderboard.

**Coarse-stage variants and particles (exp30-31).** Low-pass, bigger patches, 4x step, particle specimen: none
keeps the coarse stage under a 1-2 A source. Decision: the information is gone, not mis-measured; stop tuning it.

**Agent pilots (exp28, $1.66).** v1 too cautious (0 of 8 at 0.5 A); v2 9 of 12, applies nothing at 2 A.

**Own TEM method (eval03-04).** Joint Thon-ring fit over a defocus series: 97.0 on seeds 1-10, 96.5 on fresh
seeds vs 91.3 baseline. Leaderboard **94.0**.

**Side entries.** 1.9: our Thon fit 91.5 vs reference 75.2. 3.7: 79.2. 3.9 audit: 6 findings.

**Probe shift (exp32-36).** Idea: a probe shift commutes with the source blur, a defocus step doesn't. Coarse
hand-over E 7 vs 53 at 1 A, no runaway at 2 A, but aligned counts unchanged (the rings are the limit). Real
Themis: C1 70.4 nm, 2% over 5 blocks. Decision: keep as the robust coarse stage; plateau for full alignment,
so try a new idea.

**Parallax / tilt-corrected BF (exp37-38). Breakthrough.** Idea: each detector pixel's bright-field image over a
scan shifts by grad W, and a source blurs the image without moving it. Key fix: overlap-normalized correlation
(windowed FFT read 30 nm as 11.3 nm). Real Themis: C1 66.0 nm, coma, three-fold under 4 nm in every quadrant,
filtered file agrees. Sim: 12 of 12 at 1 and 2 A where the Ronchigram loop gets 1 and 0. Decision: new direction.

**End to end and real-scan imperfections (exp39-42).** Raw draws: 12 / 12 / 11 of 12 at 1 / 2 / 5 A with a scan
coarse stage (after fixing shifts pinned at the search edge). Drift breaks it (2 of 12); a second scan at a known
defocus step calibrates the scan map (the corrector is the ruler): 12 of 12 with drift, distortion and blur
together. Twin's own film statistics: 12 / 11 / 10. Second Weizmann dataset unusable (1 px disc). Prior art
checked: tcBF is established; the source-size comparison and in-loop calibration had no prior. Decision: claim
the loop and the comparison, cite the measurement.

## Dec 16: the organizers' own twin, speed, agent, leaderboard

**Head to head in a forked twin.** Idea: test the claim in the organizers' own scorer. Added the source size the
twin's STEM images already use (16-sample average, r = 1.00000 vs our sim) and a 4D-scan mode. Official seeds
1-10: Ronchigram entry 9 / 4 / 0 of 10 at ~0 / 1 / 2 A; scan tuner 10 of 10 at 1 and 2 A, every score 100.
Decision: centerpiece of the story. Wording: never "bug"; "the twin's Ronchigram treats the gun as a point source".

**Speed (fast scan tuner).** 64 x 64 scans took 13 min per alignment. Sweep on seeds 1-3 at 2 A: 32 x 32 107 s
(one 90), 24 x 24 60 s (all 100), 16 x 16 28 s (one 39), 12 x 12 fails. Seeds 1-10: 10 of 10 at 1 and 2 A.
Decision: 24 x 24.

**Agent v1 ($2.96 with pilot).** Claude picks ring check, coarse or scan; not told the source size. 28 of 30.
Two faults, both ours: the ring check ran from far out, so it read "no rings" on every gun and the agent blamed
coherence even at 0.05 A; and "stop below 1.5" left the last correction unapplied, losing two 2 A seeds.
Decision: fix the prompt.

**Agent v2 ($3.50).** 2 A: 10 of 10, chose the scan at q 0.052-0.056. But 0 of 10 at 0.05 A, 2 of 10 at 1 A:
the ring tool took its correction from lupini, set up for our sim's detector, and falsely converged on the twin.
Decision: free scripted check before paying again.

**Agent v3 ($2.82).** Ring correction from the leaderboard fit, q from a 300 nm pair (0.087 / 0.077 / 0.053 at
0.05 / 1 / 2 A), and a scan must confirm before stopping. **29 of 30**, rings used 9 and 10 of 10 at ~0 and 1 A,
never at 2 A; the one miss stopped itself with "NOT converged ... needs investigation". Caveat recorded: the q
values came from seeds 1-2, which are in the test set (an instrument calibration, the same on any seed).

**Real-data agent ($0.15).** Given the Weizmann recordings and three measurements, it rejected rings, limited
probe shift to C1, trusted parallax (C1 65.6 +- 1.5 nm), resolved the mirror ambiguity from scan rotation
agreeing across four fits (an argument we hadn't used) and found the q11 height step.

**Demo page.** Slider over source size: rings fade, parallax stays put (C1 read 30.0 +- 0.2 nm up to 3 A).

**Drift and the cliff in the twin.** 5 A drift per scan: 3 of 10 uncalibrated, 9 of 10 with the calibration
scan. 3 A: both tuners 0 of 10 with the probe-shift coarse stage. Idea: add a coarser scan round between
(as exp39b). Seeds 1-5 at 3 A: 5 of 5 (step 12 px). Full 3 and 5 A runs: see STATUS.

**Patch upstream.** Considered offering the source-size patch to the organizers. Decision (user): don't raise it.

**Literature for a higher leaderboard score.** BEACON and emittance-CNN Bayesian optimization, direct CNN
regression (Wei & Voyles, JEOL COSMO). All read the same film-limited images; none beats a measurement method on
images per alignment. Decision: diagnose our own loss first.

**Where the corrector's points go (exp44).** Held-out seeds 101-120: 60 images 91.8, 148 images 90.7. Every
seed ends with coma 11-12 nm and three-fold 34-35 nm, at the same corrector offset on seeds 101 and 102;
removing it would give about 98-99.

**Is that offset the film? (exp45).** Same corrector in our sim: on the seed-99 film the leftover is the same
vector on every draw (sd 1-2 A); on random films it is random (sd 50-230 A). Decision: it is the twin's film.
Learning it would add about 7 points and transfer to no real column. **Not applied**; added to audit finding 1.

**Fewer images (exp44, exp46, eval06).** Fine-stage defocus sets on held-out twin seeds: 5 defoci (40-120 nm)
at 30 images scored 96.2, but the twin's film could flatter it. Decided on random films instead (16 draws, same
draws per row): 5 defoci at 30 images median E 2.10, 12 of 16, against 2.45, 11 of 16 for the 10-defocus, 60-image
setting; more rounds only wander (2.35 at 40, 2.48 at 60). Decision: adopt. Official `evaluate.py` seeds 1-10:
corrector **96.3 with 28 images**, TEM 97.0, **leaderboard 96.7** (was 94.0).

**TEM-half bias (exp47).** Held-out seeds 101-120: mean 96.25; every seed 0.3-1.1 nm overfocused (two clusters).
Decision: not applied. The TEM task also has one fixed specimen and we have no random-specimen TEM sim to show
the bias is the fit's. Worth about 1 leaderboard point; not worth breaking the rule.

**Judging criteria.** Few acquisitions (28 of 150), robustness across seeds, physical reasoning, transfer to a
real microscope. Added an "Order of correction, and why" section to the summary.

**Coarse scan round step (twin, 3 A, seeds 1-5).** Probe-shift coarse stage alone: 0/10. Adding 2 scan rounds
of 24 x 24 at 12 grid px (2.3 A): 5/5, mean 91.2. At 20 grid px (3.9 A): 2/5, mean 40.0, too coarse to resolve
what the probe-shift stage leaves. Decision: 12 px; full 10-seed runs at 3 and 5 A started.

**Final twin head-to-head (`twinfork_final.txt`).** Scan tuner with the 12 px coarse scan round, seeds 1-10:
3 A 9/10 (mean 85.6), 5 A 0/10. Our submitted 28-image Ronchigram entry, same shot noise: ~0 A 10/10 (87.3),
1 A 6/10 (77.8), 2 A 0/10 (0.0); the old 60-image entry gave 9 / 4 / 0. Decision: the twin limits are below
2 A for the Ronchigram entry and between 3 and 5 A for the scan tuner. Our simulator reached 11/12 at 5 A with
64 x 64 scans and a 250 A field, which the twin's 99 A probe box does not allow; stated as a difference, not
chased.

**Packaging (summary, video, abstract).** Idea: lead with the score and the finding, one figure that carries the
argument, every number traced to `align/results/` or `align/LOG.md`. Test:
summary exported to PDF (`packaging/topdf.py`, letter, 0.75 in, 10.5 pt): 3 pages at first, 2 after cuts. Video c4
rendered at 1:55 with ~405 words (~210 words/min, too fast); cut to ~330 words at voice rate +10%: 1:48. Twin
numbers from the finished `twinfork_final.txt`: 28-image Ronchigram entry 10 / 6 / 0 of 10 at ~0, 1, 2 A (mean
87.3, 77.8, 0.0; the 60-image version gave 9 / 4 / 0); scan tuner 9/10 at 3 A (85.6), 0/10 at 5 A, so the twin's
scan limit lies between 3 and 5 A. Decision: the summary figure is the twin head-to-head over ~0-5 A
(`packaging/fig_summary.png`, from `video/figs_c3.py`, which now reads both result files); video opens on 96.7.

**Video redesign (v5).** The user found c4 too static (lecture slides, white space). Idea: a new renderer
(`video/v5render.py`, Pillow frames streamed to ffmpeg, keyed to the narration markers from `tts.py`): dark
full-bleed frames over a drifting Ronchigram texture, the 96.7 counting up, bars growing, 28 of 150 image tiles
lighting, the Thon spectrum fading as the source sweeps 0 to 3 A while the parallax pair stays in place (demo
frames), the cliff chart drawing itself. Test: 3-scene sample `video/v5_sample.mp4`, 32 s. Decision: wait for the
user's approval of the look before building the other scenes ("Next" dropped; ends on the head-to-head).
Full v5 build after approval: 8 scenes, 1:32 (`video/v5.mp4`, chapters `video/v5 - chapters.txt`). Honest scene
now shows the twin drift result it narrates (scan tuner, 2 A, 5 A drift: 3/10 uncalibrated, 9/10 with the
calibration scan, `align/results/twinfork_explore.txt`); "Next" dropped, ends on 96.7 and the twin scan results
(10/10, 10/10, 9/10 at 1, 2, 3 A). Review notes applied: cliff lines labeled in place, tile counter lands on 28,
2 A dot row labeled with a red 0, one pixel's image at 0 A beside the same pixel at the swept size with fixed
crosshairs. Watched at 1 frame/s: fixed checkmarks drawn before their tiles, the chart's first dot before its
cue, an empty 4 s at the start of the twin scene (now bar slots), and overlapping labels in the real-data wipe.
The 3 A Thon frame from `demo/frames.json` still shows a faint central ring; it is the simulated frame, kept as is.

**Valency, measured from the logs (no new runs).** Idea: credit only what the six Dec 14 searches changed, each
against the `pre-valency` tag. Outcome: Sawada (found by Valency) took the twin corrector from 81.8 to 90.9 and
random films from 40.1 to 80.6, and is the stage behind 96.3 with 28 images; Lupini took the wrap-free sim from
56.6 to 99.2 and gave the ring-contrast measure the agent and coherence map use. Not credited: the source-size
question (our audit) and the 4D-scan fix (separate prior-art search). Decision: write it up in `align/VALENCY.md`
and skip the paid with/without-literature agent test. README's stale AFM plan replaced with the relevance section this
entry fits.

**Video v5, last two gaps.** The 3 A Thon frame still shows a faint central ring (it is the simulated frame), so
the Limit scene now carries the measured ring match beside it (exp24: 0.135 at 0 A, 0.062 at 2 A, 0.053 at 5 A
against a ~0.05 noise floor), each bar appearing as the sweep reaches its size. The end card adds the scan tuner's
0/10 at 5 A, so the video states the twin limit as the summary does. Length unchanged, 1:32.

**Audit report revised for a first-time reader.** Idea: lead with impact, keep wording neutral. Changes to `audit/REPORT.md`: a
two-paragraph lead (finding 3 with the twin head-to-head, finding 1 as the shortcut measured and not used), the
table's "Kind" column replaced by what each finding changes, with numbers; "leak", "dishonest" and "Not a twin bug"
removed; "Fix" renamed "Suggested change"; the metric-bias note moved to the end. Findings and numbers unchanged.
Decision: audit revised for a separate 3.9 submission; no separate write-up for 1.9 (not requested).

**Scan tuner dose, stated.** From `align/twinfork/run.py` (fast setting FINE=24,5,2): 4 probe-shift coarse
rounds of 2 x 2 positions (16 frames) plus two 24 x 24 scans (1,152) = 1,168 detector frames per alignment, each
at 320 counts per 8 x 8 bin, i.e. the Ronchigram's 5 counts/px; about 40x the Ronchigram entry's 28 images. With
MID=24,12,2 at 3 A: 2,320. Added to the summary; the TEM bullet folded into the header to keep two pages.

**Video review.** Two gaps: nothing on screen named the entry or challenge, and the twin scene showed the
scan tuner winning without its cost. Added a title line on the opening scene (event, challenge 3.8, entry title)
and "at about forty times the dose" to the twin narration and its label, matching the summary. 1:34.

**Reproduce check of the twin fork (Dec 16).** Followed the README from a fresh TEM-view clone at 54f8bba: the
committed patch failed on `js/techniques.js`, because it had been generated with `git diff` while part of that
file's change was staged. Regenerated with `git diff HEAD`; it now applies cleanly and the clone matches our fork
file for file. The README's `FINE=24,5,2` was missing the search radius (run.py needs 4 values); now
`24,5,2,10`. Smoke test, seed 1 at 1 A, scan: 100 in 60 s, as in the logged run.

## Dec 16: README reproduce steps run from a fresh clone

Idea: a reader following the README from a fresh clone should get the same numbers. Test: fresh clone from GitHub, README steps in order, seed 1. Outcome: `uv sync` failed because `pyproject.toml` needs `vendor/DTMicroscope` and `vendor/TEM-view` and the README did not clone them. With both added: leaderboard seed 1 scored 97 with 28 images; the patch applied; twin at 1 A, seed 1: Ronchigram 73 (not aligned; 63 in `twinfork_final.txt`), scan 100 in 61 s. The 73 vs 63 is our own shot noise, not the twin: `run.py` draws all Poisson noise from one `default_rng(0)` stream shared across every arm and seed of a run, so seed 1 at 1 A run alone sees different noise than it did after the 0.05 A arm. The leaderboard seed 1 matches eval06 (97). Decision: two clone steps added to the README.

## Dec 16: video v6

Idea: v5 ran 1:32 of a 2:00 limit; use the time for figures and smoother pacing. The twin scene's empty bar slots sat on screen while the narration introduced them. Test: v6 adds a loop scene, shows the twin plot as a small card beside the twin Ronchigram (blurring with source size) and a 4D-scan pixel image, then grows the card to full width as the bars fill; scenes crossfade over 0.5 s instead of dipping to black, and each scene's last line names the next. Outcome: at +5% voice the cut ran 2:06; back to v5's +10% with two lines trimmed, 1:58. Decision: v6 for submission. The card and camera moves live in `video/motion.py` so later scenes can reuse them.

## Dec 16: scan tuner at ~0 A, and v6 revisions

Idea: the twin plot had no scan bar at ~0 A because that arm was never run; assuming 10/10 is not a result. Test: `FINE=24,5,2,10 run.py 1-10 0.05 scan`. Outcome: 10/10, score 100 on every seed, 59-63 s each. Decision: bar added to the v6 twin plot and the narration ("all ten from zero to two"). Same pass: still backdrop, fix-scene plot relaid out with a y axis, "scanning" in place of "scan" where the voice said "skin", no comma before "though". 1:58.

**Stability check (Dec 16).** Idea: show the scored result holds beyond seeds 1-10 and the twin counts are not one lucky noise draw. Test: fresh clone, organizers' `evaluate.py` on seeds 11-50; the recorded ring command rerun exactly; seeds 1-10 at 1 and 2 A run twice in a new order. Outcome: 96.1 on seeds 11-50 (corrector 96.0, TEM 96.2), 40/40 aligned. The exact rerun matches `twinfork_final.txt` seed for seed. The two new runs matched each other: `run.py` seeds one noise stream at 0 for the whole run, so a run is deterministic and its order picks the draw. On that second draw: ring 6/10 at 1 A (76.8 vs 77.8), 0/10 at 2 A; scan 10/10 at both (100.0, 98.4 vs 99.8). Which seeds fail at 1 A changes with the draw (seed 3: 93 then 37), the count does not. Decision: summary and README state the unseen-seed score and the second draw.

**Third noise draw and references (Dec 16).** Idea: two draws with the same 1 A count could be luck; a third draw tests whether the count itself is stable. Test: `run.py 1-10 2,1 ring` (reversed order, so new noise). Outcome: 2 A 0/10 again; 1 A 9/10 (mean 81.2), against 6/10 and 6/10 before, so 21 of 30 runs. Failing seeds: {1,4,5,8}, {1,3,9,10}, {4}; none fails all three, seeds 2, 6 and 7 never fail. The 1 A result is a per-run success rate near 70%, not a fixed set of hard seeds. Decision: state "6, 6 and 9 of 10 on three draws" in the summary, README and abstract; the 2 A claim stands as is. The video (v6) keeps "six at one angstrom", true of the recorded draw. Also: added numbered references to the summary and a full list to the README, verified against Crossref and Zenodo; Akima & Yoshida is Microscopy 63 (2014), not 2015 as Valency gave it. Checked the scored submission: stock twin, only the organizers' kit patch, only allowed calls.

**Author names (Dec 16).** Added "Vadim Pascua - UW Chemistry, Raftery Lab" and "Batool Mutawe - UW Applied Mathematics" to the video opening (footer above the source line, v6 re-rendered, 1:58), the summary header, README (Authors line and a Cite section), audit report and the 1.9 and 3.7 write-ups. To keep the summary at two pages: header links shortened, figure width 43%, three short phrases cut.

**Scan tuner repeat draws (Dec 17).** Idea: the scan tuner's 10/10 at 1 and 2 A rested on one or two draws. Test: `NOISE=1` and `NOISE=2` (new setting in `run.py`, the shot-noise seed), seeds 1-10 at 1 and 2 A. Outcome: 10/10, all 100, at both sizes on both draws (`twinfork_scan_draws.txt`); with the recorded run and the redraw, 40/40 at each size over four draws. Decision: claim "10/10 on every draw".

**Low-dose scan tuner (Dec 17).** Idea: the scan tuner spends ~40x the Ronchigram entry's dose (1,168 frames at 320 counts per binned pixel against 28 images); parallax aligned 11/12 at 0.3 counts/px in simulation (exp38), so it may not need it. Test: `DOSE` setting (counts per 8 x 8 binned pixel per frame), 2 A, seeds 1-10. Outcome (`twinfork_dose.txt`): dose 40 (~5x the Ronchigram entry's total) 8/10, mean 87.0; dose 8 (~1x) 5/10, mean 66.2; Ronchigram entry 0/10. Failures at low dose end at scores 20-80, close but outside. Decision: try putting the dose in the last round, where the shifts to measure are smallest.

**Dose split between fine rounds (Dec 17).** Test: per-round `DOSE`, 2 A, seeds 1-10, same total (16 per frame-pair) (`twinfork_dose2.txt`). Outcome: 4 then 12: 7/10 (81.3); 12 then 4: 3/10 (51.9); 16 flat (~2x total): 7/10 (75.1). The first round only has to get close; the last has to measure small shifts, so that is where the electrons belong: at equal total dose, 4/12 matches twice the dose spent evenly. Decision: before claiming "7/10 at equal dose", run two more draws of 4,12, the same split at 1 A, and 2,14 (running, `twinfork_dose3.txt`).

**Agent v3 on held-out seeds (Dec 17).** Idea: the agent's ring-contrast thresholds (q 0.065) were set from seeds 1-2 and it was tested on 1-10, so a reviewer could call that tuning on the test set. Test: v3 unchanged, seeds 11-20 at ~0, 1, 2 A, $2 cap per size (user approved, $2.59 spent; total API spend $12.02 of $15). Outcome: 30/30 aligned, all 100. Rings then a confirming scan on all 20 at ~0 and 1 A; scan only on all 10 at 2 A (`twinagent_v3_src*_11-20.json`, `twinagent_v3_heldout_11-20.log`). Decision: report 59/60 over seeds 1-20.

**Equal-dose split, repeated (Dec 17).** Outcome (`twinfork_dose3.txt`): 4,12 at 2 A gives 7/10 on all three draws (means 81.3, 85.7, 72.8), so 21/30 at the Ronchigram entry's total dose, against 0/30 for that entry. 2,14 drops to 5/10 (72.4): the first round needs enough dose to get close. Decision: the claim "at equal total dose, 7 of 10 at 2 A on each of three draws, vs none" is solid. 4,12 at 1 A running.

**3 A and drift repeat draws, first (Dec 17).** Outcome (`twinfork_draws_3A_drift.txt`, NOISE=1): 3 A with the coarse scan round 8/10 (79.2; recorded run 9/10); 5 A drift with the calibration scan at 2 A 10/10 (99.5; recorded 9/10). Second draws running.

**Equal-dose split at 1 A (Dec 17).** Outcome: 4,12 at 1 A, seeds 1-10: 10/10, all 100 (`twinfork_dose3.txt`). At the Ronchigram entry's total dose the scan tuner aligns every seed at 1 A, where that entry aligns 6, 6 and 9 of 10. Decision: claim "at equal total dose: 10/10 at 1 A, 7/10 at 2 A on each of three draws; Ronchigram entry 6-9/10 and 0/10". Next: 5 A with more coarse scan rounds (MID=24,12,4 and 32,12,3, seeds 1-5).

**3 A repeat draws (Dec 17).** Outcome: scan tuner with the 12 px coarse scan round at 3 A: 9, 8 and 5 of 10 on three draws (means 85.6, 79.2, 58.0; `twinfork_final.txt`, `twinfork_draws_3A_drift.txt`), 22/30. Unlike 1 and 2 A, 3 A is the edge of the tuner's range in the twin. Decision: report "5-9 of 10 at 3 A over three draws" wherever "9/10 at 3 A" appeared. The second drift draw died silently after the sign calibration (no traceback reached the filtered log); rerunning it alone with full output.

**Drift repeat draws (Dec 17).** Outcome: 5 A drift per scan with the calibration scan, 2 A source: 9, 10 and 10 of 10 on three draws (means 88.9, 99.5, 99.7; `twinfork_explore.txt`, `twinfork_draws_3A_drift.txt`, `twinfork_drift_draw2.txt`), 29/30. The rerun of the second draw ran cleanly alone; the first attempt died with no output while three twin jobs shared the machine. Decision: report "9-10 of 10 with the calibration scan over three draws".

**5 A with more coarse scan rounds (Dec 17).** Test: MID=24,12,4 and MID=32,12,3 at 5 A, seeds 1-5. Outcome: 0/5 and 0/5 (`twinfork_5A_try.txt`). Decision: the twin limit is near 3 A; no more 5 A attempts.

**Defensibility review (Dec 17).** Idea: read the final summary as a skeptical expert reviewer and fix what would not survive. Ranked weaknesses: (1) commercial correctors tune on Ronchigrams daily, so "stops working on a real gun" needs its conditions stated (dose, source size); (2) the fork's blur was validated only against our own simulator; (3) no evidence the LLM beats the fixed rule in its prompt; (4) the real-data check is repeatability, not accuracy; (5) no uncertainty on counts; (6) license, timing, wording. Decisions below, one per item.

**Source-size units and literature (Dec 17).** Found: the twin's `sourceSize` is FWHM (profile.js: "effective source at the specimen, A FWHM"; the fork converts with /2.355), while our simulator's `src` is the Gaussian sd. So twin "1 A" and "2 A" are FWHM (sd 0.42 and 0.85 A); simulator "0.5 / 1 / 2 A" are sd (FWHM 1.2 / 2.4 / 4.7 A). The two agree: entry 6-9/10 at 1 A FWHM in the twin vs 10/12 at 1.2 A FWHM in the simulator; 0/10 at 2 A FWHM vs 1/12 at 2.4 A FWHM. The twin's own profiles: cold FEG 0.5, default 0.7, Schottky 1.2 A FWHM. Literature: Dwyer et al. measured 0.56 A FWHM on a Cs-corrected 300 kV FEG STEM (APL 93, 021115, 2008; Ultramicroscopy review 2010); later 4D-STEM work assumes ~0.6 A FWHM; the effective source grows with probe current (less demagnification). Real Ronchigram acquisitions run ~800 ms at 2048 x 2048 (arXiv 2412.20358), far above 5 counts/px. Decision: label every source size with FWHM or sd; scope the finding by dose and source size; test the entry at the twin's own 0.7 and 1.2 A profiles and at 20, 100 and ~1e6 counts/px (running).

**Real data, independent readings (Dec 17).** Three defocus readings from different physics on the same scan: parallax 66.0 nm; shadow magnification 64.8 nm (16.7 px shadow shift per 0.706 nm probe step, exp19, at the metadata's 0.652 mrad/px); probe-shift fit 70.4 nm, which reads ~5% high at this defocus (exp36), so ~67. Parallax on a simulated 30 nm reads 30.05 (exp38). They share only the detector's angular calibration. Decision: claim agreement of independent methods within ~2%, plus the 1.3% repeat on the energy-filtered recording.

**Binomial intervals (Dec 17).** Wilson 95% intervals on per-run success, in LOG. Runs on the same 10 seeds across draws are not fully independent, so these understate the spread over seeds. Decision: one line in the summary for the key contrasts (2 A: scan 40/40, 91-100%, vs Ronchigram 0/30, 0-11%).

**License and timing (Dec 17).** The fork is built on the hackathon's pinned TEM-view commit (54f8bba); the hackathon license (section 1) allows publishing excerpts needed to reproduce results with attribution; added `align/twinfork/NOTICE.md` with the PolyForm Noncommercial terms and Required Notice. Our own repository has no LICENSE file although the organizers ask for open source: needs the user's choice of license. Timing in the twin: Ronchigram entry 46 s per alignment (28 images), scan tuner 60 s.

**Partial results before the app restart (Dec 17).** The restart stopped four runs; finished sections: Ronchigram entry at 20 counts/px, 1 A FWHM: 10/10 (95.5), against 6-9/10 at 5 counts/px, so dose matters; at the twin's own default source (0.7 A FWHM): 6/10 (78.3) at 5 counts/px; rule baseline at ~0 A: 10/10, the agent's path on every seed. The rest resumed into `*_b.txt` files (new noise streams). License: BSD 3-Clause chosen by the user; TEM-view excerpts keep PolyForm Noncommercial.

**Fork blur check: two biases found (Dec 17).** Idea: the fork's source blur had only been checked against our own simulator. Test (`align/twinfork/blurcheck.mjs`, `scanblur_check.py`, `results/blurcheck.txt`): (a) the fork's 16-sample Ronchigram against the same compute() with 1024 Gaussian samples; (b) the fork's scan blur (Gaussian on the scan grid) against a fine-grid scan (0.19 A) blurred continuously. Outcome: (a) the 16 fixed draws spread 1.10 and 1.30 sd per axis, so the Ronchigram is over-blurred: fine-structure contrast (point source 0.612) 0.552 vs 0.571 at 0.7 A FWHM, 0.503 vs 0.536 at 1 A, 0.354 vs 0.409 at 2 A. Biased against the Ronchigram entry. (b) the scan-grid kernel is nearly a delta at 1 A FWHM (sd 0.44 scan px): parallax images r 0.988 (1 A) and 0.926 (2 A) to the reference, against 0.975 and 0.832 for no blur at all: about half the blur is missing. Biased in favor of the scan tuner. Both biases help our claims, so every twin source-size number so far is suspect. Decision: fix both in the fork with one source model: the same 16 offsets, whitened to exact mean and covariance, applied as probe phase ramps in both compute() and scan4d() (an exact incoherent sum; scans cost 16x). Stopped the three runs on the old physics; re-check, then rerun every twin source-size result on the fixed fork.

**Fork blur fixed and rechecked (Dec 17).** Recheck after whitening the 16 offsets (`results/blurcheck_fixed.txt`): Ronchigram fine contrast 0.569 / 0.531 / 0.397 against 0.571 / 0.536 / 0.409 dense at 0.7 / 1 / 2 A FWHM; scan images r 0.997 at 1 A but 0.813 at 2 A (worse than no blur, 0.832). Offline transfer-function test against an exact Gaussian up to 2.4/A (the intensity band limit): rms error 0.27 (16 random), 0.21 (16 spiral), 0.066 (64 spiral), 0.032 (128 spiral); weighted lattices worse. Decision: Ronchigram uses a 64-point sunflower spiral at the Gaussian's radial quantiles, scaled to exact sd; the scan is now exact: coherent frames on every 0.193 A grid pixel around the scan, continuous Gaussian along both scan axes, sampled at the scan positions (exact since the band limit is under the grid's 2.6/A Nyquist). Cost: a 24 x 24 scan takes over 10 min (was ~10 s), ~25-30 min per scan-tuner alignment. User chose option 1, core reruns only: Ronchigram entry at 0.7, 1, 2 A on three draws; Ronchigram at 20 and 100 counts/px at 1, 2 A; scan tuner at 1 and 2 A (`results/fixed/`). Scan-tuner results not rerun (equal dose, drift, 3 A, rule, agent) will be reported as measured on the earlier fork, with its biases stated.

**Agent on corrected physics: plan (Dec 17, ~1 AM).** Idea: the agent's 59/60 ran on the biased fork, and its prompt's ring-contrast numbers (q 0.085 / 0.077 / 0.053) were measured on over-blurred Ronchigrams. Plan, approved by the user: (1) free calibration: q after two coarse rounds on seeds 1-2 at 0.05, 0.7, 1, 2 A FWHM on the fixed fork (`qcheck` policy); if q has moved, update the prompt (v4) as an instrument would be recalibrated, and say so; (2) agent on seeds 3-10 at 1 and 2 A, which the calibration never touched, for a same-episode table against the Ronchigram-only and scan-only reruns. Cost ~$1.50, four jobs capped at $0.60 each. If it is not done in time, the submission keeps the earlier-fork agent result with its caveat. Housekeeping: old-fork result files from Dec 17 moved to `align/results/old_fork/` (README there); `run.py` sign calibration now uses the minimum source, saving ~15 min per job.

**Agent fallback to the scripted rule (Dec 17, ~3 AM).** Idea: an LLM agent on an instrument depends on an outside service; if the API fails mid-alignment the run stopped half aligned (`mickit/agent.py` returns tool errors to the model but nothing catches an API failure). Change: `finish_by_rule()` in `align/twinfork/agent.py` runs the fixed rule from any state (coarse to two applied rounds, the last ring contrast or a new check, rings if q >= 0.07 else scan, scan rounds until a proposal < 1.5, cap 14), dropping a pending correction; it serves as the "rule" baseline from the start and as the agent's fallback on an API exception or when the agent ends without stop. Rule cutoff moved from 0.065 to 0.07 to match the v4 prompt, before the queued rule runs started. Test (`align/twinfork/test_fallback.py`, stubbed instrument and fits, simulated outage): 6/6 cases give the expected sequence (failure after 0, 3, 5 steps; normal stop untouched; rule from scratch unchanged at q 0.08 and 0.06). Running agent v4 jobs loaded the file before the edit and are unaffected.

**Spend limit and overnight autonomy (Dec 17, ~4 AM).** The user raised the API cap to $50 total (all-time, so ~$37 left after ~$12.4 spent) for the next 12 hours, and authorized experimental decisions without asking; open questions get a 5-minute wait, then a decision recorded here. Half-hourly health checks of the desktop and the tower (P920, 74 one-thread jobs, 823-job queue in priority order). First tower result: the submitted entry on the stock twin, 100 new seeds (1001-1100): 100/100 aligned, mean 96.0, lowest 89 (leaderboard 96.7).

**Idea queued: joint specimen + aberration fit (Dec 17, ~4:15 AM).** Our score floor (~96) looks like specimen-texture bias: the fits treat the film as noise (60 images 91.8 vs 28 images 96.2 on held-out twin seeds; random films plateau). A ptychography-style joint fit of one specimen transmission and one aberration set to all Ronchigrams, started from the current estimate, should lower the floor and transfer to real samples, using Ronchigrams only. Plan: a proof of concept in our simulator on random films when cores free up late in the day; the submitted entry stays frozen; named in next steps either way.

**Energy spread: parallax side (Dec 17, ~4:45 AM).** Question: the twin models spatial coherence only; does temporal coherence (energy spread) change the story? Ronchigram side already measured in exp26 (12 random films, 5 counts/px): 25 A focal-spread sd (Themis X-FEG) takes the loop from 12/12 to 6/12 at 0 A source and from 1/12 to 0/12 at 1 A. Missing was parallax: `exp38_parallax_sim.py` now takes DC1 (sd in A) and averages the 4D data over 8 defocus offsets at the Gaussian's quantiles. Running on the desktop's GPU (otherwise idle): source sd 0, 1, 2 A x DC1 25 and 0, 12 draws, 320 counts per frame (`results/exp38_energy_spread.txt`). Expectation from physics: parallax shifts are first order in grad chi, and a symmetric defocus spread averages to the mean defocus, so they should hold.

**Check 05:27.** Scan tuner at the twin's default 0.7 A: 10/10 (tower); Ronchigram entry there was 20/30. Scan tuner at 1 count/px per frame (DOSE 64, 2 A): 3/3 so far. Equal dose 2 A: 9/9. Agent v4 held-out seeds 11-15: 4/4. Desktop 1 A scan job stopped after seed 8 (8/8): the tower runs seeds 7-10 one per job; the freed core runs agent v4 at 2 A, seeds 19-20.

**Energy spread: parallax result (Dec 17, 05:37).** exp38, 12 random films, 320 counts per frame, two rounds, aligned = E <= 2.6 (`results/exp38_energy_spread.txt`). With 25 A focal-spread sd: 12/12 at source sd 0, 1 and 2 A (median final E 0.34 / 0.40 / 0.66); without spread 12/12 (0.18 / 0.17 / 0.42). Spread roughly doubles the residual but stays far under the threshold. Ronchigram loop under the same spread (exp26): 6/12 at 0 A, 0/12 at 1 A. Conclusion: the main effect the twin leaves out hurts rings and barely touches parallax, as the physics predicts (a symmetric defocus spread averages to the mean defocus, which is what the shifts measure). Decision: report as supporting evidence; GPU continues with low dose + spread, 50 A spread, and a 5 A source with spread (`results/exp38_energy_spread_more.txt`).

**Check 05:58.** 4090 enabled on the tower (released from VM passthrough at runtime, no reboot or config edit; returns to the VM at the next reboot), separate container `mic-gpu`, capped at 300 W; twin container lowered to 64 CPUs for temperature (packages 82/76 C after, high 83, crit 93). Results: equal dose at 2 A 10/10 (rings 0/30); scan tuner at 1 count/px per frame (DOSE 64) 16/16 and at 20 counts/px 10/10; tower 2 A scan seeds 6-10 5/5; rule at 2 A 6/6 so far; parallax with 25 A spread at 1 count/px 12/12 (3070 Ti) and 0.3 counts/px 12/12 (4090). Desktop 2 A scan job stopped after seed 7 (7/7; the tower ran 6-10). Freed cores run an agent ablation (NOQ=1: same agent with q and its calibration removed from prompt and tool output) on seeds 3-10 at 1 and 2 A, to see whether the choice rests on the measurement. Fallback test still 6/6.

**Check 06:29: a limit for parallax.** Energy spread in our simulator (12 random films, 320 counts/frame, two rounds): parallax aligns 12/12 at 25 A sd (also at 1 and 0.3 counts/px) and at 50 A (median final E 1.23 at 1 A), but only 1/12 at 75 A (median final E 2.9 at 1 and 2 A, still falling between rounds: 4.4 to 2.9). For scale, focal spread sd = Cc dE/E: Cc 1.4 mm, 0.7 eV FWHM at 200 kV gives about 21 A sd, so 25 A covers a Schottky/X-FEG and 75 A is a gun about three times worse than that. Follow-up on the 4090: 75 A with 4 rounds (is it a plateau or just slower?), and 35 and 50 A at 2 A. Twin, tower: Ronchigram entry at 2.5 A FWHM 11/60 and 3 A 1/60 across all doses; Schottky 1.2 A 6/10 at 5 counts/px. 80 kV rings 1/18 so far: exploratory until the fit code's wavelength handling is checked. `exp38_parallax_sim.py` takes ROUNDS.

**Rings at 50 A energy spread; joint fit started (Dec 17, ~6:50).** Ronchigram loop (exp26, 12 random films, 5 counts/px) at 50 A focal-spread sd: 1/12, 0/12, 0/12 at source sd 0, 0.5, 1 A (`results/exp26_spread50.txt`), against parallax 12/12 at the same spread (exp38). Parallax 5 A source with 25 A spread: 10/12, as without spread. exp26 now takes CELLS, OUT and WORKERS.
Joint specimen + aberration fit (`align/exp48_joint.py`): one film phase map (512^2, upsampled 4x) and 10 coefficients fit to the entry's 10-image defocus series (+-40..120 nm, 5 counts/px) by Adam through the torch forward model, coefficients stepped in pi/4 units (lupini.TU), film settling 30 steps first; start = truth plus a residual scaled to E0. Smoke test, one draw, E0 2.5: E 1.33 after 50 steps. Running 12 draws x 300 steps at E0 2.5 on the 3070 Ti (`results/exp48_joint_E2.5.txt`). Simulator only, random films; the submitted entry is unchanged.

**Check 07:02: beam-energy runs cut; ablation reads.** Ring fits assume the 200 kV wavelength (ronchsim.LAM, used by lupini and the pair fits), so 80 and 300 kV rings (1/20, 0/20) measure our code, not physics. Decision: the remaining 80 beam-energy jobs (scans, ~2 h of tower time) were skipped with a placeholder and the running ones stopped; beam energy stays a stated limitation (only 200 kV tested), and the 20+20 ring results are kept as exploratory only. Agent ablation without q (NOQ=1), first 4 episodes: 4/4 aligned, and every one took the scan path (c+c+s+s), including at 1 A where the full agent uses rings. So q does not decide success here; it lets the agent use the cheaper ring path when the gun allows it. Parallax 3 and 4 A sources with 25 A spread: 12/12 each (4090). Joint fit draw 0: E 2.5 -> 1.33 (50 steps) -> 0.73 (100 steps). Rule at 2 A: 8/8, all scan.

**Joint fit, 12 random films (Dec 17, 07:15).** exp48, start = truth + a draw-shaped residual scaled to E0 2.5 (about where the entry stops), 10-image defocus series at 5 counts/px, coherent data, 300 Adam steps (~2 min per film on the 3070 Ti): median E 2.50 -> 0.55, 12/12 improved, 10/12 below E 1 (score 100). Final E: 0.34 0.11 0.16 0.52 0.48 1.13 0.96 0.34 0.91 0.78 0.59 0.61 (`results/exp48_joint_E2.5.txt`). Not yet shown: a start that is the entry's own (film-correlated) estimate, larger starts, and data from a finite source with the coherent model. Queued on the 3070 Ti: E0 4 and 6; SRC 0.5 and 1 A sd at E0 2.5 (`results/exp48_joint_more.txt`; exp48 takes SRC).

**Check 07:33.** Parallax at 75 A spread with 4 rounds: median E per round 4.37, 2.87, 2.77, 2.77 (1 A), aligned 2/12; 2 A 1/12. A floor near E 2.8, not slow convergence: at three times a typical gun's energy spread, parallax carries a bias just above the threshold. Stated as a limit. Joint fit at E0 4: median 4.00 -> 0.84, 12/12 improved. Agent ablation without q: 8/8, all scan path. Agent v4 held-out: 13/13. Two idle desktop cores run the free rule on held-out seeds 11-15 at 1 and 2 A, to pair with the agent's held-out episodes.

**Joint fit from the pipeline's own estimate (07:50).** exp48 with E0 0 starts from what exp26's loop (probe-shift coarse + 6 Lupini rounds, coherent, 5 counts/px) hands over on the same film, so the starting error is film-correlated rather than random. Smoke test, one film: entry E 1.15 -> 0.43 after 50 steps. Queued on the 4090: 12 films x 300 steps, coherent and with a 0.5 A sd source (entry images and data both partially coherent, the fit's model coherent) (`results/fixed/tower/exp48_joint_entry.txt`). Parallax with 35 A spread at 2 A: 12/12 (median E 0.89).

**Check 08:04.** Joint fit (12 random films each, 300 steps): E0 6 -> median 1.51 (12/12 improved); with a 0.5 A sd source in the data and a coherent model, E0 2.5 -> 0.99 (12/12). Model mismatch costs some of the gain but the fit still halves the residual. Twin: Schottky 1.2 A FWHM, scan tuner 10/10 vs rings 6/10. Rule with cutoff 0.05 (mis-set low): 8/8. Agent ablation without q: 11/11, scan path throughout. Drift and 3 A scans (started 06:12) still running: the exact source blur makes 3 A scans several times costlier than 2 A.

**Joint fit with a finite source (08:16).** Coherent model, data from a 1 A sd source: E0 2.5 -> median 1.91 (12/12 improved, smaller gain than 0.99 at 0.5 A and 0.55 coherent). The mismatch grows with the source. exp48 now takes MSRC: the model's own source sd, an incoherent sum over 8 sunflower probe offsets (phase ramps in the aperture plane), since a real instrument can measure its source size. Running on the 3070 Ti: SRC 1, MSRC 1, 6 films x 300 steps (`results/exp48_joint_pcmodel.txt`); the data's own source still uses ronch_pc's random offsets, so model and data agree only in distribution.

**Check 08:35: joint fit from the pipeline's own estimate.** exp48 E0 0 on the 4090, 12 random films, 300 steps: the simulated pipeline (exp26 loop) hands over median E 1.84; the joint fit takes it to 0.27 (12/12 improved, 12/12 below E 1). With a 0.5 A sd source in all images (coherent model): 2.10 -> 0.50 (12/12 improved, 11/12 below 1). The film-correlated start is not harder than a random one; this is the strongest evidence that modeling the specimen removes the floor. Next on the 4090: the same at a 1 A source, coherent model (12 films) and with the model's own 1 A source (6 films). Tower package 0 reached 84 C (high 83): our CPU quota lowered from 64 to 58. Agent v4 held-out seeds 11-20 at 2 A: 10/10; at 1 A 11-15: 5/5. Rule mis-set to 0.09: 6/6; rule with 2 counts/px Ronchigrams: 5/5. Desktop's idle cores run the free rule on seeds 16-20.

**Check 09:06.** Joint fit at a 1 A sd source, from the simulated pipeline's estimate: the pipeline itself hands over median E 7.7 there (consistent with exp26: 1/12 aligned at 1 A), and the joint fit reaches 4.75 with a coherent model (12/12 improved) and 6.26 with the model's own 1 A source (6 films; no better). Conclusion: the joint fit is a polishing step that works from within about E 4 (E0 2.5 -> 0.55, 4 -> 0.84, 6 -> 1.51, pipeline start 1.84 -> 0.27); it does not rescue a far start, where parallax already reaches E < 1. Source-aware model, random start at 1 A (3070 Ti): first film 1.80 vs 1.84 coherent, no clear gain so far.
Fewer-frames test: the 12x12 (step 10) runs calibrated the fine sign as +1, every other geometry -1: a 1.9 A step is too coarse for the one-time sign calibration at 10 nm. The 20 runs were stopped and restarted with FLIP=fine (sign -1, the value every other geometry measures) (`tower/frames12x12flip_*`); the calibration has to run at a finer step. 4090 next: joint fit from the pipeline start with 2, 4 and 6 images (DS env), for the few-acquisitions question.

**Check 09:38: joint fit with fewer images.** From the simulated pipeline's estimate (median E 1.84), 12 films, coherent: 2 images (+-80 nm) -> median 1.02 (12/12 improved); 4 images (+-60, +-100) -> 0.61 (12/12); 10 images -> 0.27. Four images already bring most films under E 1. Drift with the calibration scan at 2 A: 9/9. Source-aware joint fit at 1 A, random start: 1.80 and 1.06 on the first two films (coherent model 1.84, 1.35 on the same films): a small gain. Four idle desktop cores now run two more Ronchigram noise draws (0.7/1/2 A) and scan seeds 31-33 at 1 and 2 A.

**Check 10:09.** Joint fit from the pipeline estimate with 6 images (+-40, 80, 120 nm): 1.84 -> 0.39 (12/12). Series: 2 images 1.02, 4 images 0.61, 6 images 0.39, 10 images 0.27. Drift 10/10. 4090 next: 4 and 6 images with a 0.5 A source. Tower 796/823 started.

**Check 10:40.** Joint fit from the pipeline estimate with a 0.5 A source in the data (coherent model): 4 images 2.10 -> 0.95, 6 images -> 0.71 (12/12 each). Rings alone at 2 A on seeds 11-20: 0/10, as expected (the scan path covers 2 A). 16x16 scans 6/6. Tower 822/823 started.
Decision pending: a joint-fit polish on the stock twin (the 96.0 entry's residual is film-correlated, E ~1.8). The plan is a 10-seed test on the side; the frozen entry is unchanged and writing starts at noon regardless.

**exp49: entry + joint-fit polish on the stock twin (11:30).** The submitted entry (28 images), then 10 more images at +-40..120 nm and exp48's joint fit (film from scratch each episode, 512 grid, film on 256, a fitted gain, 300 Adam steps, ~70 s per seed on the 3070 Ti), the correction applied once, scored with the twin's score(). Zero-step check reproduces the entry (seed 1001: 97). Seeds 1001-1010: entry alone 97 97 96 97 97 95 98 97 94 97 (mean 96.5); with the polish 100 on all ten. The corrections are nearly the same on every seed (C3 about -2.9 um, A2 about 210/-105 nm): the entry's bias on the twin is systematic, as expected with the twin's one fixed film; the polish re-learns that film within each episode and carries nothing between seeds. Costs 38 images instead of 28. Running seeds 1011-1100. Stopped the source-aware random-start run (6 films, 3 done: 1.80, 1.06, 0.71 vs coherent 1.84, 1.35, 1.04) to free the GPU.

**Check 11:10.** Polish on the stock twin: seeds 1011-1072 all 100 so far (72/72 with 1001-1010); ~5 s per seed with the GPU to itself. 12x12 scans with the known sign (FLIP=fine) at 1 A: 0/4. A 1.9 A step is too coarse for the scan tuner itself, not only for its sign calibration: 16x16 (6/6) is the coarsest grid that works. Tower package 0 at 82 C with the queue nearly drained.

**exp49 complete (11:20).** Entry + joint-fit polish on the stock twin, held-out seeds 1001-1100: 100/100 aligned, score 100 on every seed (entry alone on the same seeds: mean 96.0, lowest 89). 38 images per episode. Not yet decided whether it replaces the submitted entry.

**Two submissions prepared (11:45).** `align/joint_polish.py` is the polish as a self-contained module (torch, CPU or GPU; the twin's 200 kV / 45 mrad / 512 geometry). `build_submission.py` builds `submission.py` unchanged (byte-identical to the scored file) and, with `polish`, `submission_polish.py` (entry + polish, 38 images). Organizers' evaluate.py on CPU only, seeds 1-3: 100 each, 18 s per episode (limit 5 min). Running: official seeds 1-10 on CPU, and the fork (run.py arm `polish`) at 0.7, 1 and 2 A, seeds 1-10.

**Check 11:41.** submission_polish.py through the organizers' evaluate.py, CPU only, official seeds 1-10: leaderboard 100 (every seed 100, 38 images). Fork, entry + polish at 0.7 A: seed 1 100 (the entry alone aligned 20/30 at 0.7 A). Tower 793 done, load falling.

**Polish validation queued (11:58).** Tower: 50 fork episodes, entry + polish: held-out seeds 11-20 at 0.7, 1 and 2 A, and noise draws 3 and 4 at a near-point source (seeds 1-10) (`tower/polish_*`). 3070 Ti, stock twin seeds 1001-1100: 4 images (+-60, 100), 6 images (+-40, 80, 120), 100 and 150 steps; then 300 steps on 200 more seeds 1101-1300 (`results/exp49_ablate.txt`). 4090: simulator joint fit from the pipeline's estimate on 36 random films (`tower/exp48_joint_entry36.txt`).

**Check 12:11.** Fork, entry + polish at 0.7 A: 8/8 at 100 (entry alone 20/30 aligned at 0.7 A). Stock twin with only 4 polish images (+-60, 100 nm; 32 images total): 90/90 at 100 so far. Tower 50 fork polish episodes running (~4+ min each, more at 1-2 A); packages 69/67 C.

**Check 12:42: polish on the coherence fork, held-out seeds 11-20 (tower) and 1-10 (desktop).** Entry + polish, coherent model, data from the fork's finite source: 0.7 A 20/20 aligned (all 100); 1 A 10/10 on seeds 11-20 (scores 89-100) and 4/4 on seeds 1-4 (99-100); 2 A 3/10 (scores 12-97). The entry alone on the same fork: 0.7 A 20/30, 1 A 13/30 (12/20 on seeds 11-30), 2 A 0/10 on seeds 11-20 (1 7 73 4 33 74 5 52 0 0). The polish turns the Ronchigram entry from a coin flip into 10/10 at 1 A; at 2 A the scan tuner is still needed. Stock-twin ablation: 4 polish images (32 total) 100/100 at 100; 6 images 100/100; 100 steps 63/63 so far. Real Themis joint fit (exp50) written and running: 6x6 scan-position blocks instead of a defocus series; first 60-step block stays at parallax's values (C1 66.1 nm), the -1 scan convention gives the lower loss.

**Plan to the deadline (12:50).** Experiments run nonstop; deliverables are updated and committed at a stopping point near 3:30-4 PM, with a later update only if a result changes the story. Queued: tower, 65 fork episodes (scan tuner + polish at 2 A seeds 11-20 and 1 A 11-15; polish at 1.5 A seeds 11-20; 4-image polish at 0.7 and 1 A seeds 11-20; polish at 1 A seeds 21-40). Desktop CPU: `submission_polish4.py` (polish on +-60, 100 nm, 32 images) through evaluate.py, official seeds 1-10 and 1001-1100. run.py gains arm `scanpolish` and PDS (polish defoci).

**Rule + polish (12:48).** agent.py policy `rulepolish`: the scripted rule (rings or scan by q), then joint_polish at its result; free, no API. Queued on the tower at 1 and 2 A, seeds 11-20 (compare the rule alone: 1 A 8/8, 2 A 8/8 aligned). No paid runs planned: adding the polish as an agent tool would be a new agent version this late.

**Check 13:13.**
- Simulator joint fit from the pipeline estimate, 36 random films: median E 1.65 -> 0.23, improved 36/36, 35/36 below E 1.
- Fork, polish at a near-point source, noise draws 3 and 4: 20/20 at 100. Polish at 1.5 A (seeds 11-20): 9/10 aligned (90 100 75 84 86 76 100 61 96 99).
- 4-image polish on the fork: 0.7 A 10/10 aligned but mean 97 (10-image polish: all 100); 1 A 9/10, one seed at 1 (10-image: 10/10, 89-100). On the stock twin both are 100/100. Decision: the submission keeps the 10-image polish (38 images); with a realistic beam the four images leave less margin.
- 32-image file through evaluate.py: 10/10 official seeds at 100 (kept as a measured variant only).
- Real Themis (exp50, unfiltered recording), five 6x6-position blocks starting from parallax: C1 66.27, 66.30, 66.68, 66.09, 66.33 nm (parallax 66.03), A1 0.49-0.58 nm (0.62), B2 0.5-1.0 nm, C3 0.01-0.15 um; A2 0.5-3.5 nm, the loosest. The -1 scan convention gives the lower loss in all five blocks. Consistent with parallax and across blocks; no ground truth. Filtered recording running.
- Tower package 0 at 81 C.

**Check 13:44.**
- Real Themis, energy-filtered recording: five blocks C1 65.52-66.04 nm (its parallax 65.15), A1 0.61-0.86 nm (0.85), C3 near 0; the -1 convention lower in every block. The two recordings agree to ~1% in C1 (unfiltered blocks 66.09-66.68).
- Fork polish at 1 A, seeds 21-40: 20/20 aligned (97-100). With seeds 1-20: 34/34 at 1 A (the entry alone 13/30).
- Fork polish at 2 A, desktop seeds 1-5: 0 35 37 40 69 (0/5; tower seeds 11-20 3/10).
- Stock twin: the 32-image file through evaluate.py on 1001-1100 100/100 at 100; 150-step ablation 100/100; 1101-1300 at 300 steps 25/25 so far.
- Tower package 0 reached 88 C (high 83) with only ~26 busy threads (afternoon heat soak). Our CPU allowance cut 58 -> 32, the container pinned to physical cores 0-39 (both packages), the 4090 capped at 220 W. Package 0 85 C two minutes later and falling; rechecked in 15 minutes.

**Check 14:04.** Scan tuner + polish on the fork: 2 A 3/3 at 100, 1 A 1/1 at 100 (the scan tuner alone at 2 A aligns but does not reach 100). Simulator joint fit with a 0.5 A source from the pipeline estimate, 36 films: 2.13 -> 0.66, improved 36/36, 31/36 below E 1. Stock twin 1101-1300 at 300 steps: 84/84 at 100 so far. Tower packages 68/77 C after the cuts; allowance raised from 32 to 40 (still pinned to physical cores).

**Check 14:35.** Scan tuner + polish on the fork, seeds 11-20: 2 A 10/10 at 100, 1 A 5/5 at 100 (the scan tuner alone aligns at 2 A without reaching 100; the polish alone 3/10 at 2 A). Desktop fork polish seeds 1-10: 1 A 10/10 (mean 99.3), 2 A 0/10 (mean 25.5). 38-image submission through evaluate.py: 100/100 on 1001-1100. Stock twin 1101-1300: 194/194 at 100. Tower load 9, packages 74/68 C: queued scan + polish at 2 A seeds 21-30 and at 3 A seeds 11-20 (for the evening update).

**Check 15:05.**
- Polish at low dose, 0.7 A, seeds 11-20: 2 counts/px 8/10 aligned (69 94 92 0 98 98 92 100 96 87; the entry alone at 2 counts/px aligned 1/20); 1 count/px 0/10 (all 0). The Ronchigram path needs about 2 counts/px; below that the scan tuner (16/16 at 1 count/px) is the route.
- Scan tuner + polish at 2 A: desktop seeds 1 and 4 at 100, tower seed 21 at 100 (13/13 at 100 so far).
- The rule + polish jobs (queued 12:48) had all failed at start: agent.py loaded the API module for any policy not on its no-API list, and `rulepolish` was not on it. Fixed and requeued at 15:05: 1 A expected ~5 PM, 2 A ~7 PM. No API was called.

**Correction (15:30).** Two earlier statements were wrong. (1) "The scan tuner alone aligns at 2 A without reaching 100": the files say it scores 100 on all 30 episodes at 2 A (and 10/10 at 3 A), so scan + polish adds nothing measurable; it stays an unused arm. (2) "Polish at 1 A 44/44": the count is 40/40 (desktop seeds 1-10, tower 11-40); four desktop seeds were counted twice. `align/fig_headline.py` now parses every number in the summary figure from the result files.

**Deliverables updated (16:15).** Organizers' evaluate.py, both tasks, `submission_polish.py`, seeds 1-10: corrector 100, TEM 97, **leaderboard 98.5** (`results/eval_polish_both.json`). summary.md (2 pages), README, abstract and STATUS rewritten on today's corrected-fork numbers; Figure 1 from `align/fig_headline.py`; video v6 (`video/v6.py`, renderer `v5render.py` updated, 1:51) adds a joint-fit scene and replaces every old-fork number. v5 scenes are not reproducible from the edited renderer; v6 supersedes it.

**Framing fix (16:30).** The 96.7 tuner was never submitted. Deliverables now present it as the wall standard Ronchigram fits hit (more images and rounds do not move it; the film texture biases every fit), with the joint fit as what breaks it. "Entry" no longer names the Ronchigram tuner in the summary, README, abstract, figure or video; the submission is `align/submission_polish.py`.

**Video fixes (16:50).** Opening slide: author names restored, ours/standard/baseline bars shortened so their labels no longer run under the image grid. Twin scene: the empty bar outlines are gone; a stock-twin vs 1 Å fork Thon-ring spectrum pair fills the gap until the narration reaches the numbers. Fix scene: the 4D-scan curve no longer shows a lone dot at 12/12 a second before its line draws, and the Ronchigram label moved off the blue line.

**Check 17:00.** Tower package 78/74 °C, 16 job processes. Scan + polish: 2 Å seeds 21-30 and 3 Å seeds 11-20 all 100 (desktop 2 Å seeds 1-6 likewise). Rule + polish (1 and 2 Å, seeds 11-20) ran its episodes but crashed on the result print: `rulepolish` missing from the no-API list on that line, so `A.dollars()` was called. No scores recorded, no API spend. Fixed, results removed, requeued (20 jobs).

**Summary restructure (17:40).** Lead rewritten as two blind spots (specimen bias, coherent-gun assumption) and three bolded result lines; sections merged to five; experiment IDs removed from the prose, E defined once. New Figure 2 (`align/fig_method.py`): Ronchigram at 0 and 2 Å, joint-fit E per step on one random film (exp48 with FIG set, 1.15 -> 0.09), one pixel image at 0 and 2 Å. Checked whether the learned film reconstructs the true one: correlation 0.05 raw, 0.12 after smoothing, so it is a nuisance variable that absorbs the bias, not a reconstruction; the summary says so rather than showing the film. Still two pages.

**Desktop scan + polish 2 Å seeds 1-6 done (17:50):** 6/6 at 100. Desktop CPU now free.

**Submitted (18:35 PST).** Tally form, submission ID [redacted]. Code link: commit 33ed842 (tag `submission`), repo made public after a history scan for keys (none). README discloses the pre-event work (Dec 12 dry run, Dec 14 kit, baseline and first fit). Tags: SEM/TEM/STEM, Digital Twin, AI agents, Valency MCP, Claude API credits, Student team. Public showcase consent given.

**Check 18:45.** Tower 79/74 °C. Rule + polish at 1 Å, seeds 11-20: 10/10 at 100 (rings then scan check, then the joint fit; ~28 min each). 2 Å running.

**Check 19:20.** Tower 73/58 °C. Rule + polish at 2 Å: 6/6 at 100 so far (rings rejected, scan, then joint fit; ~41 min each); 4 running.

**Check 19:55, runs complete.** Rule + polish: 1 Å 10/10, 2 Å 10/10, all 100 (seeds 11-20). Tower idle (40/32 °C), desktop idle. No further runs queued: nothing could finish and change the submitted deliverables before the deadline.

# Morning regroup, Wednesday 2026-12-16

Status: Active. Written by the supervisor session (PC Tim) at about 09:15 for the users and the grilling session
`GrillMe_New`. Sources: [night log](2026-12-16-night-log.md), `results/night_report_2026-12-16.html`,
[track T morning report](2026-12-16-track-t-morning-report.md), track pages. Numbers are the tracks' own unless marked.

## Decided by the users this morning
- The retrained tip alarm (`copilot/detect/model_v2.npz`) is the main alarm. The stored one (`model_v1.npz`) stays as
  backup. Work today aims at better results on sparse samples. Relayed to tracks A and B at about 09:10.
- The confirmation run on sparse samples in track B's loop: yes. Relayed to track B.
- The forward/backward mid-line tip-break check is included as a point in the demo. It is not relied on for the
  organisers' data, which does not contain it. Relayed to tracks A and B.

## Points to go through
Each point: what was done, the issue, the options, the recommendation.

### 1. Tip alarm: weakness on sparse samples
- Done: the retrained alarm cuts false alarms in our own simulator from 26 to about 5 in 100. On densely covered
  samples it misses no more damaged scans than before.
- Issue: on samples that are mostly empty background it misses about 14 more damaged scans per 100 (177 -> 233 of
  397). An empty background gives the alarm little to look at.
- Options: (a) one more retraining with more sparse scans or more weight on them; (b) a separate, lower alarm level
  when the scan is mostly empty (a per-scene level did not help for the stored alarm); (c) judge only the lines that
  contain structure; (d) leave it and state it as a limit.
- Recommendation: (a) today, one round only, criteria fixed before the result, verdict by about 15:00. If it does not
  help: (d). Not more than one round, because every round costs half a day.

### 2. Tip alarm: the false-alarm target, 5 or 10 in 100
- Done: the alarm level is set so that 5 in 100 clean scans raise an alarm on the calibration mix. Measured in track
  B's loop: 5.2 at steady speed, 7.0 and 10.8 with the speed planner. "Under 10" was the target in the adoption rule
  of the night plan, written when the stored alarm stood at 26 to 29.
- Issue: every false alarm removed costs missed damage. The planner changes the speed inside a scan, which the alarm
  partly reads as damage.
- Options: (a) keep the design level of 5 and report what is measured per case; (b) tighten to 5 measured in every
  case, with more misses; (c) show the demo at steady speed or with the planner in target mode.
- Recommendation: (a) and (c). State "designed for 5 in 100, measured 5 at steady speed, up to 11 with the planner".

### 3. Tip alarm: the official table
- Done: on the organisers' 40 damaged + 10 clean scans the retrained alarm is at least as good (missed 8 against 11
  in the strict case, 6 against 7 in our own case, same false-alarm rate, shorter delay).
- Issue: 50 scans are too few to prove a difference; 8 against 11 is inside the spread of repeated fits.
- Options: (a) submit the retrained alarm for both cases; (b) stored alarm for the strict case, retrained for ours.
- Recommendation: (a), as the users decided, with ranges and the stored alarm's table beside it.

### 4. Tip network (track T)
- Done: both night runs finished. Where the tip change is visible, the network's tip-shape error is 4.0 nm against
  10.2 nm for "assume the nominal tip". A third run with more double tips ends 09:50.
- Issue: double tips are not learned (6.3 to 7.1 nm against 5.9 to 6.4 nm for doing nothing). The radius number of the
  official metric beats the constant 18 nm tip on dense samples (8.5 against 9.9) and loses on sparse ones (13.6
  against 9.5).
- Options: (a) read the radius from the estimated tip map itself (track T's next step); (b) use the network only as
  tip-shape picture in the demo and as outlook; (c) feed it into the alarm (on the cut list).
- Recommendation: (a) until 18:00 as agreed; if the radius does not beat the constant tip on both sample kinds by
  then: (b). Not (c).

### 5. Quality score (track Q)
- Done: a report card for the 40 real Nanosurf scans. Per scan: a noise grade, a feedback-lag grade, and the
  smallest detail that can be trusted. The check without labels: Nanosurf scanned each spot 2 to 3 times; what one
  scan predicts as trustworthy matches what the repeat scan confirms. Corrected by track Q 2026-12-16: only 16 files
  (Clara, Albert) really test this (ratio 0.91 to 1.03, median 0.96, slightly optimistic); in the other 24 the
  prediction sits at the method's limit ("at most 4.6 nm", repeat scans gave at most 4.6 to 4.9 nm; one file has no
  usable repeat). The stronger evidence is the agreement per detail size: within 0.02 above 7.5 nm, 0.03 to 0.08 too
  high below. Also new: the lag grade agrees with a grade from the forward/backward heights alone (correlation 0.94).
- Issues: (1) no labels exist, so no order of the groups can be confirmed; only "Diana first, Clara second" is stable.
  (2) The lag grade rests on a fitted scale of the error signal. (3) In simulation the prediction fails for slow
  feedback with fast scanning: two scans then repeat the same wrong image. (4) All real files were taken with nearly
  the same settings, so "the grade drops with worse settings" is shown in simulation only.
- Options: (a) lead the write-up with the repeat-scan check and call the result "repeatable detail"; (b) lead with
  the group order; (c) add a second instrument (graphite STM repeat series) as a small extra.
- Recommendation: (a). Show the lag grade beside it as the warning for the failing corner. (c) only if a file is
  handed over today and track Q is otherwise done.

### 6. Speed planner and demo (track B)
- Done: the planner saves about half the scan time at equal image error on structured samples (simulation), nothing
  on rough silicon. The agent demo and the viewer work. Recording is planned for this evening.
- Issue: with fixed line time the planner raises false alarms (10.8 in 100 with the retrained alarm).
- Options: record at steady speed; record with the planner in target mode; both.
- Recommendation: track B names the mode; the recording shows the alarm, the forward/backward point and the planner.

### 7. SimuScan
Corrected 2026-12-16 about 09:40 (the first version wrongly called it a simulator the organisers did not use).
- What it is: the outside program behind the organisers' image-based scenes (bacteria, DNA, geometric, mixed): 8 of
  150 official training scans and 6 of 50 validation scans. The two clean bacteria scans among them cause both
  official false alarms (false-alarm rate 0.20 = 2 of 10 clean scans).
- What it would give: many real scenes of exactly the type behind our official false alarms, to measure and perhaps
  lower them. So far track A used 1000 imitation bacteria scans as a stand-in.
- Issue: whether SimuScan can be downloaded is not verified; an outside program to install; a few hours.
- Options: check availability first (minutes); if available, generate clean scenes and measure false alarms only;
  also train on them; no.
- Recommendation: check availability today (a person or a track with the users' consent). If it installs within an
  hour: measure false alarms on a few hundred clean scenes; train on them only if the measurement shows a clear gap.
### 8. Graphite data
- Done: another session listed the existing graphite scans: many atomic-scale STM scans, no atomic-scale AFM, no
  set with both a parameter sweep on clean graphite and a confirmed lattice.
- Options: use the best existing repeat series (64 STM scans of one day) as a small extra for the quality score;
  measure new data; skip.
- Recommendation: skip new measurements. The repeat series only if track Q has time; data stay inside the institute.

### 9. Publishing
- Issue: the public repo is built from an allowlist that is still empty. One file of the quality score comes from
  another project of the user (cleared for publication later). Code freeze is Thursday 12:00.
- Options: publish that file; replace it by a short plain levelling; leave the levelling out.
- Recommendation: decide today; fill the allowlist Thursday morning.

### 10. Does the code look well designed?
- A critic subagent is reading the code for parts that look overcomplicated or fitted by hand to our data. Its list
  with suggestions follows; the users then choose what to simplify before the freeze.

### 11. Time
- Today: alarm retraining for sparse samples (verdict about 15:00), sparse confirmation run, forward/backward point,
  tip-network radius until 18:00, demo recording in the evening.
- Thursday until 12:00: numbers with ranges, figures, clean-up from the critic's list, allowlist. Then write-up and
  video. Submission Friday 05:59.

## Decisions of the users after two grilling rounds (2026-12-16, relayed by `GrillMe_New`, passed to the tracks)
- Order for today: 1 alarm fixed (track A's combined retraining), 2 demo chain (tip-removed image, error curve, double
  tip), 3 quality-score material, 4 critic's fixes, 5 graphite. Demo chain complete tonight; recording Thursday 08:00
  to 10:00; numbers and clean-up until 12:00. Submission form: team information, video link, 2-page report, public repo.
- Alarm: design level 5 in 100, measured values reported; new alarm for both official cases with the old one's table
  beside it; line-number inputs dropped with a soft warm-up and the cost stated; no lower level on empty scans; no
  second sparse round. Demo scene: the combined round's alarm is used if it finds at least 45 of 48 at 512 lines,
  else the demo is recorded with 1024 lines and the reason stated.
- Tip shape stays a core deliverable; the users doubt the radius as a metric: no more work on the radius number.
  Viewer: error curve (rms height difference of estimated and true tip, apexes aligned, nominal tip as reference
  line) and the tip-removed image; `contracts.TipMap` agreed between tracks A, B, T.
- Double tips: the users insist on them as the centrepiece. Track T is asked to discuss with a Fable advisor why the
  network does not learn them (representation, slow training, data with only double tips). A classical route is
  being proposed to the users (hard stop 18:00).
- Quality score: both checks shown (repeat scans first, lag from the two scan directions second), groups in two tiers.
- Graphite: yes, 2 hours at most, by session `Tim-SimuScan` on PC Tim, scans in a local folder outside git; nothing
  of it into anything public until clearance.
- SimuScan: not run; one sentence in the write-up. Feedback-loop idea: outlook sentence only.
- Blind test: no message to the organisers; the table on the 40 + 10 scans is handed in.
- Publishing: a copy of the cleaned state with fresh history, started by the users themselves at the end; no
  publishing work by any session before.

## Closing decisions of the morning grilling (P1 to P4, 2026-12-16, relayed by `GrillMe_New`, passed to the tracks)
- P1 Double tip, two routes in parallel. (1) Track T diagnoses with a Fable advisor (memorise-test on pure double
  tips first); if a concrete fix shows by 18:00, one training run overnight, result Thursday 07:00; no long training
  before its plan has reached the supervisor. (2) A classical route by session `Tim-SimuScan` on PC Tim with its own
  files: check for the double image and the two-peak tip read from isolated spikes, on a demo scene with a double
  tip. Hard stop 18:00. Pass mark: found in at least 20 of 24 runs and tip error better than the nominal tip. Claimed
  for scenes with isolated sharp objects only, not for the official table. Whichever passes goes into the demo; if
  neither, the double tip is shown as an illustration and named as an open problem.
- P2 Video: live view as an operator sees it (scan, live tip picture, tip-removed image), no truth during the scan;
  one "check against truth" frame at the end with the true surface, the error before and after and the tip error
  curve. Tables and images against the truth go into the document.
- P3 Metrics: the radius goes into the official table because the organisers' scoring asks for it. Our own headline
  numbers for the tip shape: tip-shape error (rms height difference, apexes aligned) and image error after tip removal.
- P4 Viewer layout: track B's proposal A, "operator's screen".
- Graphite (result 2026-12-16, session `Tim-SimuScan`, outside git): 282 of 672 existing STM scans graded; no reliable
  dependence of the grade on scan speed in the existing data; lag grade unusable on lattice scans. Found on the way:
  `copilot/quality/score.py` reports lag grade 1.0 when the lag could not be measured (passed to track Q to fix).
  Users' decision on graphite in the write-up is open (leave out / one sentence / measured series).
- Graphite clearance (2026-12-16, reported by `GrillMe_New` as the users' statement: "open for us to use freely"): graphite
  images, numbers and figures may go into the write-up, the video and the published results. Unchanged: the scan files
  stay in the local folder on PC Tim and out of git; institute paths go into nothing published. The inventory had noted
  that the scans belong to several people; the users confirm the clearance covers all sets used before publication.

# Draft: image quality without a reference (challenge 1.12)

Status: second draft, 2026-12-16, track Q. Users' decisions so far: both checks, repeat scan first, lag second; groups in two
tiers, no ranking; half a page in the 2-page report. Wording of the short form approved 2026-12-16 (version of the morning). Approved 14:45, through `Hack_Supervisor`:
the long-form paragraph on tip degradation, and the wording on the score as a reward, with its limits. The short form was extended afterwards
to the three asks of the challenge and approved as a whole at 15:00. The sentence on lost contact was replaced at 16:00 (users). At 17:30 the users asked for the
connection of heights and sizes; they accepted its corrected wording at 19:00, the new tip sentence in the limits at 18:00, and the sentence on 11 to 25 nm. First the short form, then the long
form (part A), captions (B) and sources (C).

## Short form (about half a page with the figure; for the 2-page report)

**Image quality without a reference (Nanosurf, 1.12).** *Score.* Nanosurf gave us 40 unlabelled scans of rough silicon. Each spot
was scanned two or three times, and that is our label: detail on the sample comes back in the next scan, random noise does not.
From the forward and backward pass of a *single* scan we predict how well a repeat would agree, for each detail size, with nothing
fitted to the data. The prediction follows the measured agreement closely (panel A: 33 scan pairs, typically 0.01 apart, slightly
too optimistic for the finest detail). Detail is repeatable here down to about 5 to 6 nm, depending on the group.

Repeatable is not the same as true: in simulation, a slow feedback loop on a fast scan repeats the same wrong image. So the score has
two grades from 0 to 1, noise and feedback lag. On the 40 scans noise gets 0.72 to 0.84 and lag 0.60 to 0.70: lag costs more than
noise in every scan. We compute lag from the recorded error signal; the shift between forward and backward heights supports it
(panel B, correlation 0.94). Diana and Clara show less lag, Albert and Bob more; this describes the scans and is not a ranking.

Noise and lag are errors in height, detail is a width. We connect them by comparing error and structure at each width: slow feedback follows wide bumps and
flattens narrow ones, so its error grows as detail gets finer. The smallest reliable detail is the width at which the height error reaches 0.7 times the height
of the structure. For the feedback alone this is its -3 dB bandwidth,
turned into a length by the scan speed (speed divided by bandwidth). Counting slow feedback as well, the smallest reliable detail is 11 to 25 nm, depending on the group.

*Reward (simulation).* The score works as a reward: the loop finds settings 1.4 to 2.8 times faster at equal error. A
simpler reward does as well from good start settings; from a bad start on silicon only the score avoids accepting a worse image.

*Tip degradation (simulation).* We image reference surfaces of the same sample class with the estimated tip and with a fresh one; the
tip counts as degraded when the resulting grade falls below the operator's goal. With the known tip the median grade drops from 1.00
to between 0.51 and 0.78 for four kinds of damage. With an estimated tip it is a demonstration: the grade is often too good.

*Limits: no labels exist; all files were taken with nearly the same settings, so the effect of worse settings is shown in
simulation only; the tip is only known to be no blunter than 40 nm on these files. Lost contact can be recognised from the recorded error signal and a short test strip, whose speed is set from the scanner's resonance; on silicon, across 90 simulated scanners at the usual noise, it misses 2 % of the scans that lose contact, against 17 % with a fixed strip.*

**Figure, `summary_1_12.png`:** "A: agreement between two scans of one spot, predicted from the single scans and measured;
each point is one scan pair at one detail size. B: lag grade of the 40 scans from two signals. Grey line: equal."

## Short form, cut version (322 words, for the 2-page report; approved by the user on PC Nick, 2026-12-16 21:34)

The longer approved short form above has 508 words and stays as it is. Same numbers here, sentences shortened. Left out: the four groups, the check of the lag grade
from the heights (panel B), the -3 dB bandwidth, the 40 nm bound on the tip, lost contact. Works with `report_page_example.png` or with `summary_1_12.png`.

**Image quality without a reference (Nanosurf, 1.12).** *Score.* Nanosurf gave us 40 unlabelled scans of rough silicon, each spot
scanned two or three times. That is our label: detail on the sample comes back in the next scan, random noise does not. From the
forward and backward pass of a *single* scan we predict, with nothing fitted to the data, how well a repeat would agree. Prediction
and measurement are typically 0.01 apart (33 scan pairs; slightly too optimistic for the finest detail). Detail is repeatable here
down to about 5 to 6 nm, depending on the group.

Repeatable is not the same as true: in simulation, a slow feedback loop on a fast scan repeats the same wrong image. So the score has
two grades from 0 to 1. On the 40 scans noise gets 0.72 to 0.84 and feedback lag 0.60 to 0.70: lag costs more than noise in every scan.

Noise and lag are errors in height, detail is a width: slow feedback follows wide bumps and flattens narrow ones, so its error grows as
detail gets finer. The smallest reliable detail is the width at which noise and lag together reach 0.7 times the height of the
structure, here 11 to 25 nm, depending on the group.

*Reward (simulation).* The loop finds settings 1.4 to 2.8 times faster at equal error. A simpler reward does as well from good start
settings; from a bad start on silicon only the score avoids accepting a worse image.

*Tip degradation (simulation).* We image reference surfaces with the estimated tip and with a fresh one; the tip counts as degraded when
the resulting grade falls below the operator's goal. With the known tip the median grade drops from 1.00 to between 0.51 and 0.78 for
four kinds of damage; with an estimated tip it is a demonstration.

*All files were taken with nearly the same settings; worse settings are shown in simulation.*

## A. Long form

**The question.** An AFM image carries no label that says how good it is. Nanosurf gave us 40 scans of rough silicon,
also without labels. We ask two things of each scan: how fine is the detail you can rely on, and what limits it?

**Our label is the repeat scan.** Nanosurf scanned each spot two or three times. What is on the sample comes back in
the next scan; random noise does not. So we compare two scans of one spot, separately for coarse and fine detail. In
33 of 35 pairs the cleaned images agree with a correlation of 0.94 to 0.98; in two pairs, both with the same file, the
alignment failed. The images look noisy, but down to about 5 to 6 nm, depending on the group, they are mostly repeatable detail. Scans of
different spots, put through the same steps, do not agree in fine detail (at most 0.08 below 11 nm).

**One scan is enough to predict this.** Every scan is recorded twice, forward and backward. From these two passes we
predict how well a repeat scan would agree, with no constant fitted to the data. For detail above 7.5 nm the prediction
is typically within 0.02 of the measured agreement; below that it reads 0.03 to 0.08 too high. In the 16 scans where the limit
can be resolved, the predicted smallest repeatable detail is 0.91 to 1.03 times the measured one. In the other 24 the
prediction is "at most 4.6 nm", the finest value our method can report at this pixel size; repeat scans gave
at most 4.6 to 4.9 nm there (one scan has no usable repeat).

**What limits the scan.** Two grades show it: noise, and feedback lag (the tip follows the surface too late). In
all 40 scans lag costs more than noise: scanning slower or with a higher gain would be expected to help more than averaging.
The lag grade comes from the recorded error signal. The heights alone support it: lag shifts the forward and backward
pass in opposite directions, and a grade computed only from that shift correlates with ours at 0.94 over the 40 scans.

**Repeatable is not the same as true.** This is why the lag grade stands beside the repeatable detail. In simulation,
where the true surface is known, slow feedback with fast scanning gives two scans that agree at 0.92 but match the
true image at only 0.24: they repeat the same error. A blunt tip also repeats. We therefore say
"repeatable detail", never "true detail".

**From height errors to detail size.** Noise and lag are errors in height, detail is a width. We connect them by comparing error and structure at each width: slow feedback follows wide bumps and
flattens narrow ones, so its error grows as detail gets finer. The smallest reliable detail is the width at which the height error reaches 0.7 times the height
of the structure. For the feedback alone this is its -3 dB bandwidth,
turned into a length by the scan speed (speed divided by bandwidth). Counting slow feedback as well, the smallest reliable detail is 11 to 25 nm, depending on the group.

**A criterion for tip degradation (simulation).** The score has a second part for the tip. We image reference surfaces of the
same sample class with the estimated tip and with a fresh one; the difference, relative to the height of the structure, gives
the tip grade. The tip counts as degraded when this grade falls below the operator's goal. With the known tip the grade drops for
every kind of damage we simulate: from 1.00 to a median of 0.64 for gradual blunting, 0.58 for a fracture, 0.78 for a double tip and 0.51
for debris (20 scans each). On our demo sample, chosen because it shows the tip well, the tip breaks from 2 to 15 nm radius:
the grade falls to 0.35 to 0.41 and raises the alarm in 48 of 48 scans, and no alarm comes in 48 scans with a fresh tip. In the
recorded demo run the overall grade is back at 0.95 after the tip exchange.
The limit is the tip estimate. On mixed samples and all four kinds of damage, the grade from the estimated tip is too good by more than
0.1 in 26 of the 49 damaged scans where it is shown. So the criterion holds when the tip is known; with an estimated tip it is a
demonstration.

**The score as a reward (simulation).** The score works as a reward: the loop finds settings 1.4 to 2.8 times faster at equal error
(simulation). A simpler reward does as well from good start settings; from a bad start on silicon only the score avoids accepting a
worse image.

**Guard against polished images.** Smoothing an image after the scan makes it look better. If the error signal was saved,
we can detect it, because height and error must fit together at every detail size. All 40 files pass. When we smoothed
them ourselves by one pixel along the scan line or in both directions, all 40 fell below the limit. Lighter smoothing, or smoothing only across the
lines, is mostly missed.

**The four groups** fall into two tiers: Diana and Clara show less feedback lag, Albert and Bob more. This shows in the
error signal and in the heights. Inside a tier we give no order. No labels confirm the tiers: they describe these
scans and are not a ranking.

**Limits.**
- All real files were taken with nearly the same settings. That the grade drops with worse settings is shown in
  simulation only.
- In simulation the one-scan prediction holds on silicon over wide ranges of noise, gain, speed and tip size. On structured
  samples it fails for slow feedback with fast scanning. We do not claim it for any sample or any setting.
- The lag grade uses a scale for the error signal that is fitted per run. The height check supports the split between the
  groups; it does not confirm single files: in the two Bob runs, whose grades hardly differ, the two signals do not
  agree file by file (0.48 and -0.60).
- On the real files the tip is only known to be no blunter than 40 nm (from the sharpest bumps in the image); its shape is not estimated. The criterion for tip degradation is tested in
  simulation only.
- Choosing the settings is tested in simulation only. (a) From sensible start settings the plain difference between forward and
  backward pass steers the search about as well as our score. From a bad start it fails on silicon (true error 2.1 times the
  default, reported as success) and on spikes (goal not met); on microstructures it does as well. (b) From the bad start our score keeps the
  error, but on spikes 7 of 8 searches end at a scan slower than the default; tuning gain and speed first avoids this, but needs more scans.
  (c) Lost contact can be recognised from the recorded error signal and a short test strip, whose speed is set from the scanner's resonance; on silicon, across 90 simulated scanners at the usual noise, it misses 2 % of the scans that lose contact, against 17 % with a fixed strip. (d) The score sees neither an oscillating loop nor force nor tip wear. (e) On
  microstructures the chosen gain lies 2 % below the stability limit of the simulated scanner; an instrument needs a margin. (f) Our default settings are cautious, which is part of the gain. (g) A search takes 33 to 38 scans and pays off
  only after 22 to 98 further scans with the same settings.

## B. Figures and captions

1. `report_card.png`: "Report card of the 40 scans. Left: the noise grade and the lag grade of each scan; the lower one
   limits it. Right: smallest repeatable detail, predicted from one scan (filled) and measured with repeat scans
   (open). Values at the dashed line mean 'at most 4.6 nm', the limit of the method."
2. `repeat_figure.png`: "The same spot scanned twice. After cleaning, the two images show the same detail; in the finest
   band about half of it is noise."
3. `structured_misses.png`: "Simulation. With slow feedback and fast scanning two scans agree with each other (blue) but
   not with the true image (green). The prediction from one scan (orange) falls in between."
4. Appendix, `lag_compare.png`: "Lag grade from the error signal against the same grade from the heights alone. Left:
   heights as recorded, r = 0.94. Right: scanner offset removed, r = 1.00. The right panel is not independent evidence,
   because offset and error scale come from one fit that makes both signals agree."
5. `tune_report.png`: "Simulation. The score as a reward for choosing scan settings. Top: image error of each scan of one
   search, estimated by the score (blue) and true (orange). Bottom: time saved by the best setting found so far, against the best
   possible one (black)."
6. `report_page_example.png` (shows a Nanosurf scan, needs the reference to the challenge data): "Quality page of one scan, made from this scan alone.
   Cross-section, not to scale: real surface (brown), recorded line (blue) with its noise band, and the tip, which arrives late (feedback lag, orange).
   Heights are typical values (rms) over the whole scan. 15 nm is the smallest reliable detail, the width from foot to foot of a bump at which noise and
   lag together reach 0.7 of the structure's height. The tip is no blunter than 40 nm, judged from the sharpest bumps."

For the short form: `summary_1_12.png`, two panels in one file. Long form with two figures: 1 and 3.

## C. Where the numbers come from

All from the [track page](../../knowledge_base/plans/track-q-quality.md), sections in brackets; scripts in this folder.
Real data: repeat pairs, controls and prediction ("Signal against noise on the real data", `repeat_pairs.py`), report
card (`report_card.py`), summary figure (`summary_figure.py`: r 0.996, median difference 0.010, 90 % below 0.056; the pairs
share scans, so they are not 33 independent tests), lag check (`lag_compare.py`), smoothing by us (`smoothing_control.py`). Simulation: slow feedback
("Simulated repeat scans", `structured_misses.py`), from the job's own rows, not independently rerun. Tip criterion ("Tip grade with the
final alarm", `tip_damage.py`, alarm `model_v3`); demo sample: `results/track_b/demo_seeds_500_547_model_v3.txt`, goal 0.75; 0.95 after the
exchange: track B's page, one recorded run per scenario. Choice of scan settings ("Optimisation loop"): `tune_report.py` and
`tune_cost.py`, seeds 901-908, numbers in `tune_report.txt` and `.csv`. Lost contact and the order of tuning: `variants_report.py`, seeds 911-918. Test strip set from the resonance: `matched_check.py`, seeds 951 and 952, 90 simulated scanners; loop: `matched_loop.txt`, seeds 941-948. Smallest reliable detail: `copilot/quality/lateral.py`, medians per group (Diana 11.0, Clara 14.5,
Bob 22.8 and 25.0, Albert 22.9 nm).

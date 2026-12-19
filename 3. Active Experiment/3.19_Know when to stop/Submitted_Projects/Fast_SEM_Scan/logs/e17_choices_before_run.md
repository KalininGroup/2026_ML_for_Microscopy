# E17 (post hoc): extra images and painted shells together; choices fixed before any E17 number

Written 2026-12-16 02:50 EST. No E17 model has been trained.

## Why, and what had been seen

All E15 and E16 results. E15 (extra PFIB and Zeiss images) reduced the errors that differ between trainings on two of the three unstable Nital fields but not the shared under-call on the Q980_9h_AC Overviews. E16 (painted shells) reduced the shared under-call where the shell is visible but not the unstable fields, and accepted one VEGA3 image 80.6 pp off (file 190), which the starter-only rule refuses. The two changes seem to act on different errors. E17 combines them. It is post hoc on all 12 fields and all other-microscope images: a description, not a test. The starter-only models stay the headline.

## The change

Exactly E15 plus exactly E16, nothing re-tuned:
- Images, sampling (even samples starter, odd samples extra) and guards of logs/e15_choices_before_run.md. Never a view of the held-out specimen, never VEGA3, never InLens.
- Shells of logs/e16_choices_before_run.md (p 0.5, f 0.20 to 0.99, t 0.3 to 0.95, inside the label, label unchanged) on BSE patches of both the starter and the extra images. SE patches are never painted.
- Same settings, 4000 steps, folds, seeds 0 to 2, one model at a time, into runs_e17/.

Stop: free disk under 2 GB, a run crashing twice, or not done by Wed 16 Dec 18:00 EST.

## Evaluation (once, everything reported whatever it shows)

As E15 and E16: single-view errors, the E12 rule with the same tau sweep (2.5 pp named), the other microscopes (VEGA3 separately: the only unseen instrument), the light and dark interior diagnosis, and the harm check on AsCast and Q980_0h_WC. File 190 is reported by name.

**Reading fixed in advance.** "Better than both": mean fast BSE error over the 12 fields below 2.13 pp (E15) and mean slow BSE error below 1.41 pp (E16), with no wrong accept on the 12 fields at 2.5 pp. "Safe to recommend" needs in addition no wrong accept on the 11 VEGA3 fast BSE images at 2.5 pp. Anything else is reported as it is.

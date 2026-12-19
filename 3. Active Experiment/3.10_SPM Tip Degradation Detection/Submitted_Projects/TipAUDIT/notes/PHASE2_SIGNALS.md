# Phase 2 — what the per-line signals tell us

Numbers: [results/phase2_feature_ranking.md](../results/phase2_feature_ranking.md).
Figures: `results/figures/phase2_ranking.png` and `phase2_signals_class{1..4}_*.png`.
Code: `src/tipdet/features.py` (44 causal signals per line), `scripts/phase2_signals.py`.
Training scans only; validation was not looked at.

## How signals were ranked

Each signal was used alone as a simple alarm, in three flavours (single-line spike, 5-line
median, 20-line median, each against earlier lines of the same scan). The threshold lets 1 of
30 clean scans false-alarm. A scan counts as caught only if the alarm fires at or after the
true onset and had not fired before it.

## Findings

1. **The best signal is a one-line "innovation" spike.** `innov_signed` compares each line with
   the straight-line prediction from the two lines before it, and asks whether height suddenly
   went up. Alone it catches 38 % of all damaged scans **within 3 lines**: 70 % of debris,
   47 % of fractures, 33 % of double tips. It fires too early on 10 % of scans.
   Reason it works: the scene changes smoothly from line to line; a tip that just changed does
   not, and a bigger tip can only add height.
2. **Signals that describe one line by itself are dominated by the scene.** Sharpness, curvature,
   spectrum and trace–retrace mismatch step cleanly at the onset on regular scenes (gratings), but
   on sparse scenes (pores, beads, bacteria) they rise and fall as features enter and leave the
   line. Alone, none catches more than about 17 % of scans.
3. **Nothing catches gradual blunting.** The best single signal reaches 20 % within 100 lines.
   The change per line is tiny, and a slow drop in sharpness looks like a scene getting smoother.
4. **Trace–retrace mismatch is weak** (not in the top 30). It only carries information on steep
   edges.
5. **Both pixel sizes behave similarly**, with 1 nm/px a little easier for the spike signals.

## What this means for Phase 3

- Abrupt classes (fracture, double tip, debris = 3 of 4 damage classes): build on the innovation
  spike, and add the "is the change located at existing edges, across the whole line" checks to
  cut the early false alarms.
- Blunting needs evidence that is conditioned on the scene: compare how sharp the sharpest
  features are **when features are present**, accumulated over many lines (CUSUM), instead of a
  raw per-line value.
- A small learned model over these signals plus short-window context is the natural next step,
  with the simulator available to generate more training scans if the organizers allow it.

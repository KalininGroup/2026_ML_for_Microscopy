# PLAN3: active diagnosis (item 6 of round 2). Written BEFORE any case of this test was simulated. SIMULATED, contact mode (round 1 twin, frozen).

## Idea
One scan cannot tell a blunt tip from a round surface (round 1 verdict). Add ONE extra scan of the same area with different settings (speed x0.5, gain x0.7: safe, never raises force) and let the diagnosis compare the two scans. Static causes (blunt tip, round surface, tilt) do not change between the scans; lag causes shrink as v/Ki (predicted factor 0.5/0.7); drift grows with frame time (z ramp x2); ringing from a too-high gain falls sharply at 0.7 x gain.

## Allowed answers (5)
none | lag-limited ("gain too low OR scan too fast, cannot tell which": both obey error = slope x speed / gain) | high gain | drift | tip-or-round ("cannot tell, blunt tip or round surface").
Truth -> acceptable answers: none -> {none, tip-or-round}; low -> {lag}; fast -> {lag}; high -> {high}; drift -> {drift}; blunt -> {tip-or-round}.
Advice per answer (fixed now, no tuning): none: no change; lag: speed x0.5; high: gain x0.5; drift: wait 30 min; tip-or-round: replace tip (harmless on a round surface).

## Data
Development: round 1 dev generator (particles, film; dev ranges), seeds 5000-5029 per cause (180 cases). Unseen: round 1 unseen parameter ranges (noise, cantilever, sample, piezo) but TWO NEW surface types never used before: pillars (flat-topped cylinders on a film) and hills (a few broad Gaussian hills, deliberately round), seeds 700000-700029 per cause (180 cases), scored once.

## Diagnosis
Gradient boosting on robust features of scan 1 and scan 2 and log-ratios (error rms, high-frequency share, z-drift estimate, peak curvature radius, lag fit). Features computed by round 1 diag.features (frozen) plus ratios in round2/active/. Trained on development only; code hashes written to FROZEN3.md before the unseen tables exist.
Reference arms (reported, not part of the pass rule): the same classifier on scan 1 only (passive, 5 answers); settings-only classifier.

## Pass rule (all must hold on unseen)
A1 acceptable-answer rate >= 85 % of all 180 cases.
A2 truth none: answer none or tip-or-round in >= 90 % (never blamed on gain, speed or drift).
A3 informative, not just abstaining: recall of high >= 70 %, of drift >= 70 %, of none (answer exactly none) >= 40 %, and the answer tip-or-round makes up <= 35 % of all answers (by design blunt tips are 1/6 of cases and every 'none' case may also hedge, so 1/3 is the honest maximum; lag-limited covers two causes by design and is not counted as an abstention).
A4 the extra scan is safe: peak force of the probe scan above 2 x the known-good scan peak in <= 5 % of cases.
A5 height error after the advice: better than (a) always slower and (b) idealised hand rule (rho 0.65 of the loop limit) with the 95 % bootstrap interval of the mean log ratio entirely below 0 (same method as round 1).
A6 passive classifier with the same answers must score lower on A1 than the active one (the extra scan must add something): active A1 minus passive A1 >= 5 points.
PASS only if A1-A6 all hold. A failure is reported as such.

(Amendment 17 Dec, before any dev table was read and before unseen existed: A3 abstention wording above; the first draft said both abstaining answers <= 45 %, which the case mix makes impossible: low+fast+blunt are 50 % of truths.)

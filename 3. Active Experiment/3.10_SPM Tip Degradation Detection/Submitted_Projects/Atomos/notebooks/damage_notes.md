# Tip damage notes: Challenge 3.10

Written by Eryn (materials) with Claude, from the **training** scans in `notebooks/02_scan_viewer.ipynb`. Last updated Thu 17 Dec, late morning (after Adry's all-scan tests).

**How to read this:** sections 1–4 are the short version (what works, what we learned, what failed, what's left). Section 5 has the exact recipes for the code. Appendix A keeps every per-scan observation.

---

## 1. Status at a glance

| Tip number | What it measures | Status | Key evidence |
| --- | --- | --- | --- |
| **T1** apparent tip radius | how blunt the tip must be, from the narrowest bumps: R = w²/(4h) | ✅ **works**, our strongest number; ⚠️ false alarms on clean fibres | Adry, all 200 scans, averaged lines: rising on blunting 24/40, fracture 28/40, double 11/35, debris 25/39; perfect on gratings; but clean linear fibres z > 3 on ~28% of lines (fixed 0–96 baseline) |
| **T2** trace/retrace mismatch | parachuting (feedback lag) | ✅ stable, but a **helper only** | Flat on all clean scans; moves only on tall, steep samples; no class information |
| **T3** narrowest hole/gap | "holes shrink" | ⚠️ works on some scans, false-alarm risk | 042 −12, 082 −40; clean bacteria 027 +5.6 |
| **T4** ghost score (copies at one offset) | double tips, debris | ❌ **not working** | Autocorrelation failed; copy count was counting noise (section 3) |
| **T4b** weaker-partner rate (new) | on fibres/DNA: how many strong peaks gain a weaker neighbour 5–45 nm away | ✅ debris 8/10, double tip 3/12; **blunting 0/10, fracture 0/11, clean 0/15** | Marks added-point damage on thin features |
| **T5** lopsidedness (v2: measured from the **centre** of the top) | merged double-tip copies (sideways offsets), debris | ✅ on beads, **classifier only** (not the alarm) | v2 removes the false signal on flat-ended fractures (149: +5.0 → +0.1); 070, 034, 044 stay +5; blind to up/down offsets (113, 097, 137) |
| **T6** informativeness | is there anything to measure in this line? | 📝 idea only, untested | — |
| **T8** pore hole shape (new) | on pores: do holes all tilt the same way (centre slides sideways line by line), and their width ÷ height | ✅ **works on pores at 5 nm/px**; partly at 1 nm/px (tested on 24 scans) | Clean, blunting, fracture: no tilt, width/height 1.00; double tips with a diagonal offset tilt (047, 129, 110); sideways/up-down offsets and debris change width/height |
| **T9** flat tops (new) | how flat the tops of bumps are: (width just below the top) ÷ (width 30% below the top) | ✅ **separates flat-ended fracture from blunting**; classifier only | Flat-ended fractures 10/15 rise, blunting 1/20, round fractures 0/5; clean bacteria rise too (not for the alarm) |
| **T11** lower-flank slope (new) | slope of the lower flanks of tall bumps (drawn by the side of the tip, whatever the bead size) | ✅ **alarm-ready with a gate** (median flank slope < 1.2, spread < 2.5): gated clean max 1.39; catches 12 bead/bacteria scans v1 misses | Blunting 6/9, round fracture, debris rise; flat-ended fracture and double tip don't |
| **T7b** grating change speed (new) | on gratings: did the change happen in one line or build up? | ✅ blunting 26–93 lines, fracture/debris 0; with T7, **all 4 classes separate on gratings** | 14/14 train non-double gratings |
| **T7** grating edges (new) | on gratings: how far each ridge's left and right edges moved, and how deep the trenches still look | ✅ **works on gratings** (tested on 19 scans); **alarm-safe**: clean ≤ 0.02 px, double tips caught 4 lines after onset | Clean: 0.0 px; double tips move **one** edge by the true offset; blunting/fracture move **both** edges equally; debris **collapses trench depth** |

**Damage type (classifier):** hand-written rules are weak (also Adry's finding). The radius rise (T1) separates **{blunting, fracture}** from **{double tip, debris}**. **On gratings, T7 also separates double tip from debris; on pores, a hole tilt (T8) means double tip; flat tops (T9) separate flat-ended fractures from blunting.** Round fractures vs blunting, and double tip vs debris off gratings, are still open.

**Important:** every test so far asks "is the signal there?" (using the true onset). None has been run through the real detector, which has to catch damage **fast** without false alarms. Only Adry's scoreboard answers that (section 4, item 1).

---

## 2. What we learned (the physics)

1. **An AFM image is the surface "dilated" by the tip: bumps look wider and holes look narrower.** Damage makes both stronger. So **measure widths, not heights**: thin DNA or fibres barely change height (~2 nm) but widen by 20–30 px.
2. **Use the narrowest features, never the average.** A scan line cutting along a strand makes a fake wide bump even with a perfect tip (clean 010: the same strand is 10 px or 50 px wide).
3. **Turn widths into an apparent tip radius, R = w²/(4h).** A narrow bump of height h imaged by a round tip of radius R is about 2√(R·h) wide at half height. Converting removes the effect of feature size: raw width gave a false alarm on clean bacteria (027, z 22); R gave 0.
4. **Compare each scan only with its own lines 0–96** (damage never starts before line 103). Absolute values mean nothing: clean 081's mismatch is 4× clean 010's.
5. **Parachuting flips sides between trace and retrace; a damaged tip doesn't.** Averaging the two lines cancels parachuting (seen directly on 070, line 303) **and removes noise peaks** (070 lines 0–96: 72 "peaks" on the trace, 2 real bead tops on the average).
6. **Apex damage vs added-point damage.** Blunting and fracture change the apex, so the narrowest features widen. A double tip or debris adds a point or lump but usually leaves the main apex sharp, so the narrowest features stay narrow. This is what splits the classes into two groups.
7. **A double-tip copy comes in three forms**, set by offset vs feature size:
   - **separate** (offset bigger than the feature: thin fibres, 097),
   - **merged shoulder** (offset smaller than the feature: 070's beads, "cells in mitosis"; on gratings a **shelf** on one side of each ridge, 082),
   - **hidden** (second point deeper than the features are tall: 003, 052, 061, 102). Hidden copies are physically undetectable: 4 of 30 training double tips. Every team misses them.
8. **Gratings give an exact before/after.** Their stripes run down the image, so every line crosses the same ridges and each edge can be compared with the same edge in lines 0–96 (Eryn, scan 112: "the dark trench gets thinner, the ridge thicker and starts earlier"). A **double tip** moves **one** edge of every ridge outward by the offset (the copy draws the ridge again, shifted); a round **blunt or fractured** tip moves **both** edges equally; **debris** lumps (spread up to ~60 nm) bridge across the trenches, so the trenches look much **shallower**. If the second point is lower (082, Δz 2.35 nm), the moved edge shows a **shelf** Δz below the top; if not (112, Δz 0.01 nm), the ridge just looks wider.
9. **On pores, a double tip turns round holes into tilted lenses** (Eryn, scan 047: "thin, oval, lens-shaped, tip of the lens not at the centre, all pointing the same way"). Only the overlap of each hole and its copy (shifted by the offset) still images as a hole, so it becomes a lens across the offset, centred half an offset away, the same for every hole; holes narrower than the offset vanish. A blunt tip shrinks holes evenly, so they stay round. A **diagonal** offset tilts the lenses (their centre slides sideways line by line); a **sideways** offset makes holes narrower but not shorter; an **up/down** offset makes them shorter but not narrower.
10. **A flat-ended fracture prints its flat end onto every bump** (Eryn, scan 149: "only the taller bump has a flat plateau, the shorter one is rounded"). The flat end rests on a bead's highest point and slides across it, so lines passing near the bead's top get a plateau about as wide as the flat end (149: ~46 px for a 37 nm flat end plus the bead's own curved top), shrinking as the line moves away from the top (49 → 38 → 20 px); lines crossing the bead's side stay rounded. For any **rounded** dome the width near the top and the width further down have a fixed ratio whatever its size, so a blunt tip (bigger dome) doesn't change it; a flat end does.
11. **The sample changes too, and that causes false alarms.** Raw roughness rose 40% on two clean scans (013, 027); whole-line levelling breaks on tall samples; empty regions tell us nothing; real data has one-line glitches (010, line 610). Hence: per-feature shape numbers, robust z-scores capped at ±5, and an informativeness gate.

---

## 3. What we tried: worked and didn't

| Idea | Result | Why |
| --- | --- | --- |
| Narrowest bump width (raw) | ❌ false alarm on clean bacteria (027: z 22) | Tall rods and small dots have different natural widths |
| **Apparent radius R = w²/(4h)** | ✅ clean ~0; fracture 056 27.5, blunting 042 14.5, double tip 082 16.7 | Removes the feature-size effect |
| Raw roughness | ❌ drifts +40% on clean scans | Measures the sample, not the tip |
| Trace/retrace mismatch | ✅ stable on clean; ⚠️ only moves on tall, steep samples; can **drop** after blunting | Blunt tips remove parachuting tails |
| Ghost by 2D autocorrelation | ❌ no rise on 070/097/034 | Natural spacing (touching beads) sits in the same 5–40 nm range; copies merge into the central lobe |
| Ghost by copy count (trace only) | ❌ looked like 097: 262, but **counted noise peaks** | On the averaged lines there are too few real peaks; the score divided by a near-empty baseline |
| Lopsidedness at half height, signed | ❌ ~0 even on 070 | The shoulder sits near the top; beads lean both ways and cancel |
| **Lopsidedness 30% below the top, size only, strong peaks, trace + retrace averaged** | ✅ 070 +6.5, 034 +5.1; clean ≤ ~1 | Matches where the shoulder is and how clusters behave |
| Step vs ramp (fracture vs blunting) | ❌ doesn't separate | By the time the alarm fires, many blunting tips have finished blunting |
| Hand-written class rules | ❌ weaker than learned models (Adry) | Drafts from a few scans; real data overlaps |
| T1 on averaged lines vs min(trace, retrace) (Adry, all scans) | ✅ averaged better on every class (24/28/11/25 vs 21/25/9/19) | Averaging cancels parachuting and noise |
| T1 fibre-angle correction w / √(1 + dx²) (Adry) | ❌ too noisy per line; dropped | Confirms the angle explanation; fix planned in the alarm instead (moving history) |
| T5 v1 on all scans (Adry) | ⚠️ rose most on **fracture** (16/39) | Flat-ended fractures make flat-topped bumps; measuring from the single highest pixel picks a random point on the plateau |
| **Flat tops (T9): width just below the top ÷ width 30% below** | ✅ flat-ended fractures 10/15 (z > 3), blunting 1/20, round fractures 0/5 (as expected) | A flat end prints a plateau; a blunt (round) tip only makes bigger domes |
| **T5 v2: measure from the centre of the top** | ✅ flat-ended fractures 149 +5.0 → +0.1, 036 +2.5 → −0.3, 114 +2.5 → −0.4; 070, 034, 044 unchanged at +5 | The centre of a flat top is well defined; the highest pixel isn't |
| T1 gated to tall-feature scans (bacteria/beads) | ❌ fires before onset on bacteria blunting (022, 033, 109); clean 1 nm beads 069 evidence 696 | Apparent radius ≈ feature radius/2 + tip radius: feature size dominates |
| **Lower-flank slope (T11)** | ✅ beads alarm-safe (clean max 1.31); catches 8 bead v1 misses | Below a round feature's equator the image is the tip's side profile |
| **T4b and T8a line by line, as alarm signals** (all 30 clean train scans, 30–60-line windows) | ❌ for the alarm: clean worst moments reach damage levels (T4b: 027 1.0, 095 0.64, 075 0.58, 074 0.55; T8a: 027 1.0, 130 1.0, 123 0.96) | Short windows have lucky streaks; aligned bacteria slide the same way (mimics tilt and copies). **Use both in the classifier only** (whole scan after the alarm, where they were clean) |
| Signed lopsidedness in px on bacteria (T5s) | ❌ double tip 103 moves strongly (−34 px, t −7.6), but so do clean 027 (+99 → −8 px) and blunting 022 (+72), 109 (−71) | Bacteria in a scan are often **aligned**, so slanted crossings lean the same way and change with the scene; the double-tip sliver (~offset, 10–35 nm) is smaller than these natural shifts |
| **Grating change speed (T7b)** | ✅ blunting rises over 26–93 lines; fracture and debris in 0 lines; with depth/asymmetry, 14/14 train gratings classed correctly | No sample noise on gratings, so step vs ramp finally works |
| **Pore hole tilt: centre slide per line (T8a)** | ✅ same-direction share 0.50 → 0.98 (047), 0.97 (129), 0.83 (110); **0.50 on every clean, blunting, fracture and debris pore scan** | Diagonal offsets tilt every lens the same way; nothing else does |
| **Pore hole width ÷ height (T8b)** | ✅ at 5 nm/px: clean/blunting/fracture 1.00 → 1.00; double tip 015 → 0.73, 110 → 1.43; debris 062 → 0.78, 076 → 0.55. ⚠️ at 1 nm/px too few whole holes in 200 lines | Sideways/up-down offsets and debris shrink holes in one direction only |
| **Grating edge shifts + trench depth (T7)** | ✅ clean 0.0 px; double tips: one edge moves by the true offset (082 +21.2 px vs 21; 100 +27.6 vs 25; 020 −6.3 vs −6; 112 −4.8 vs −6); blunting/fracture: symmetric (042 ∓2.9, 035 ∓16.7, 026 ∓18.4); debris: depth 0.06–0.64× | Uses the fact that a grating is the same on every line |

---

## 4. What we still have to solve (in priority order)

1. **Test the numbers in the real detector.** Our tests prove a signal exists; the score depends on how **fast** it is caught and on the **worst** moments of clean scans (they set τ). T1 already got weight 0 in Adry's tuner: check whether he used the ±5 cap, the lines 0–96 baseline, and averaged trace + retrace; and compare with the organisers' `apparent_log_radius`, which measures similar physics.
2. **Double tips: 0 of 10 caught on validation** (baseline and team v1). Coverage in train now: gratings T7, pores T8, beads T5 + T5c, fibres/DNA T4b (3 of 12). Still open: bacteria (big smooth rods: tried a signed shift, T5s, failed; see section 3) and most fibre/DNA double tips. Bacteria are a candidate **explained failure case** for the video: the offset is a few % of a rod, and aligned rods make natural one-sided shifts larger than the copy. Options:
   - copy count redone on the **averaged** lines, with a normalisation that doesn't divide by a near-empty baseline;
   - ~~shelf test for gratings~~ → **done as T7** (one-sided edge shift). Remaining grating blind spot: an offset purely along the stripes (065: dx = 0) is invisible.
   - ~~holes for pores~~ → **done as T8** (hole tilt and width ÷ height). Remaining pore blind spot: 1 nm/px scans with a sideways offset (088), where holes are big and few.
2b. **T1 false alarms on clean fibres** (Adry): the fixed lines 0–96 baseline can be unrepresentative (066: two near-vertical fibres at the top look extra sharp; diagonal fibres lower down look wider with a perfect tip). Adry is testing a moving-history baseline in the alarm.
2c. ~~Up/down double-tip offsets on beads~~ → **done as T5c** (columns): 113, 097, 137 at 0.25–0.28 vs ≤ 0.12 for clean/blunting/fracture beads.
3. **Classes within each pair:** flat-ended fracture vs blunting now works (T9); on gratings all four classes now separate (T7 + T7b); still open elsewhere: **round fractures vs blunting** and **double tip vs debris**.
4. **Test on more scans.** Each number was checked on 7–24 of 150 training scans; T5's settings came from one scan (070).
5. **T6 informativeness:** untested. Needed for empty regions (022, 028) and sparse baselines (013: 16 peaks in lines 0–96).
6. **Speed:** the copy count compares all pairs of peaks in a 200-line window; it must be updated line by line, not recomputed.

Open questions from the observations (also in section 5): should a mismatch **drop** count as damage? What cap on each line's z (±5 is a guess)?

---

## 5. Recipes (exact definitions for the code)

### 5.1 Common recipe (every tip number)

1. **Per-line clean-up:** average trace and retrace, then subtract each line's median. Don't tilt- or bow-level the whole line (tall features break levelling). The numbers below are local (prominence, widths), so a sloping background doesn't matter.
2. **Noise:** `noise = 1.4826 · median(|diff(line)|) / √2` over lines 0–96. **Peak threshold** `P = max(5·noise, 0.3 nm)` (0.3 nm = the organisers' visibility threshold).
3. **Baseline:** the tip number on lines 0–96 → `med` and `spread = 1.4826·MAD`, floored at `max(spread, 0.05·|med|)`.
4. **Robust z:** `z(y) = (T(y) − med) / spread`, **capped to [−5, +5]**.
5. **Direction:** only the damage direction counts (stated per number).
6. **Evidence:** CUSUM `S(y) = max(0, S(y−1) + z(y) − k)`, k ≈ 1 to start; combine across numbers; `p = S/(S + c)`; `p = 0` for y < 103.
7. **Gate:** if T6 says the line is uninformative, add 0 and wait.

### 5.2 T1: Apparent tip radius ✅

- Per line: smooth with a 3-pixel moving average; find local maxima; keep those with prominence h ≥ P (as `scipy.signal.peak_prominences`); width w = distance between the first points left and right of the peak that fall below `peak − h/2`; **R = w²/(4h)**.
- Pool peaks from the last W lines (W = 8 at 1 nm/px, 4 at 5 nm/px; need ≥ 3). **T1(y) = 10th percentile of R.**
- Direction: **up only.**
- Weak spots: single spike lines on clean scans (074, 123: handled by the cap); damage visible only as twins (070, 097) or only in gaps (101, 077).
- Script: `notebooks/tip_number_tests.py` (trace only, older version); `notebooks/class_features_test.py` (averaged lines).

### 5.3 T2: Trace/retrace mismatch ✅ (helper)

- `d = trace − retrace`; `T2(y) = median(|d − median(d)|)` (already in `my_detector.py`).
- Direction: **both** (a drop after blunting on tall, steep samples: 042, 040, 035).

### 5.4 T3: Narrowest hole/gap width ⚠️

- Same as T1's width, on the **negated** line; **T3(y) = 10th percentile of hole width w** (in px; R doesn't work for holes: clean 027 z 29).
- Direction: **down only.**
- Ideas not yet tested: holes per informative line dropping (077); depth of holes compared with similar-width holes earlier (clean 074: small pores are naturally shallow).

### 5.5 T4: Ghost score ❌ (not working)

- Physics: a double tip copies every feature at the **same offset** (5–40 nm, any direction, 0–3 nm lower). Debris: several copies, up to ~60 nm.
- Failed: 2D autocorrelation; copy count on the trace (counted noise). Ideas are in section 4, item 2.
- Script of the failed copy count, for reference: `notebooks/ghost_copy_test.py`.

### 5.5b T4b: Weaker-partner rate ✅ (fibres, DNA: added-point damage)

- **Physics (Eryn, scan 031):** below the onset each fibre gains a **fainter, parallel copy** on the **same side**, starting at the onset line (the copy only exists once the tip has two points), with its ends shifted up/down by the vertical part of the offset. Debris adds several such copies (3–5 lumps). A blunt or fractured tip only makes fibres wider; it never adds copies. Natural neighbouring fibres are there before and after.
- **Recipe:** per line (trace + retrace averaged), peaks with prominence ≥ P; strong = ≥ max(3P, 0.3 × the 95th percentile of baseline prominences). For each strong peak, look for a **weaker** peak (prominence 20–85% of it) 5–45 nm away. **Partner rate** = partners per strong peak over a block of lines; compare the block after the change with lines 0–96. No fixed distance is needed, so fibres at any angle count.
- **Results** (fibres, DNA, bacteria; train; lines 0–96 → onset+50 … +250):

  | Class | Partner rate rises by > 0.2 | Examples |
  | --- | --- | --- |
  | Debris | **8 of 10** | 057: 0 → 0.84, 140: 0.03 → 0.70, 133: → 0.71, 045: 0.02 → 0.58, 067: → 0.40, 000, 019, 132 |
  | Double tip | **3 of 12** | 072: → 0.81, 068: → 0.46, 051: → 0.44 |
  | Blunting | **0 of 10** (max +0.07) | |
  | Fracture | **0 of 11** (all fall) | |
  | Clean | **0 of 15** (max +0.06) | |

- **Reading:** a rise means **added-point damage (double tip or debris)**, never blunting or fracture: a stage-1 signal for the **classifier** on thin-feature samples. **Not for the alarm:** line by line over 30–60 lines, clean scans reach 0.5–1.0 (027, 095, 075, 074, 032), as high as damage (`notebooks/alarm_check.py`). **Side bias doesn't separate double tip from debris** (debris 0.32–1.00, double 0.37–0.85: lumps can sit on one side too).
- **Double tips it misses, and why:** offsets purely up/down on near-vertical fibres (085: 0, 10 nm; 089: 0, 5 nm) shift the fibre along itself, so physically nothing to see (like 065 on gratings); bacteria (004, 078, 103: big smooth rods, copies merge, not separate); DNA with many natural neighbours (024: already 0.42 before); 001, 021 (021 barely visible: max change 0.7 nm).
- Script: `notebooks/ghost_side_test.py`.
- **Why clean fibres spike line by line (Eryn, clean scan 043):** no two fibres are truly parallel; the look-alikes are fibres that **meet in a narrow V** (e.g. near (715, 730) → (880, 870)), **cross at a shallow angle** (columns 230–390 near line 300), or cross as an X with a fainter (lower) fibre. In a single line each looks like a double-tip copy (two close peaks, one fainter); the difference is that a real copy is **truly parallel** (same fibre shifted), so its distance stays the same on every line, while a V or a crossing keeps changing it.
- **T4c, parallel partners only** (`notebooks/ghost_persist_test.py`): count a partner only if its signed distance has stayed within 1.5 px for ≥ 10 consecutive lines (6 at 5 nm/px), following the fibre up to 12 px sideways per line (4 at 5 nm/px). Line by line (60/30-line window) **clean worst cases drop to ≤ 0.07** (043 0.47 → 0.01, 095 0.64 → 0.03, 027 1.0 → 0.00, 032 0.51 → 0.07). Damaged: **5 nm/px copies survive** (051 0.38, 019 0.35, 132 0.38, 067 0.19) and 072 0.30; but most **1 nm/px catches are lost** (068, 057, 045, 140, 000 → ≤ 0.06): on rings (circular fibres) an up/down copy's in-line distance changes around the curve, and debris has several lobes, so the nearest partner switches between them. 133 has no baseline (silent).
- **Trade-off for Adry to score:** T4b (60-line window) catches more but needs τ ≈ 0.47 (2 premature); T4c is far quieter on clean (τ could drop to ~0.08) but catches fewer, mostly straight fibres at 5 nm/px. Possible combination: T4c in the alarm, T4b in the classifier.

### 5.6 T5: Lopsidedness ✅ (beads; classifier only)

- Average trace and retrace; find peaks as in T1; keep strong ones (prominence ≥ max(3P, 0.3 × the 95th percentile of **baseline** prominences). The baseline floor matters: with only 3P, small fibre bumps count and clean fibre scans look lopsided more often).
- **v2 (use this):** find the **centre of the top**: the middle of the run of pixels within max(3·noise, 2% of the prominence) of the top. Then the left and right widths **30% below the top**, measured from that centre; per peak `a = |w_left − w_right| / (w_left + w_right)` (size only, no sign). v1 measured from the single highest pixel, which is random on a flat top (flat-ended fracture).
- **Use in the classifier only, not the alarm.** It rises on few damaged scans, but some clean scans with rings or rod ends (091: 22% of lines z > 3; 043: 11%) are naturally lopsided, which would only push τ up. In the classifier, clean scans don't matter (they're only classified if the alarm fired).
- **Blind to up/down offsets** (113, 097, 137 ≈ 0): it compares left with right only.
- v2 script: `notebooks/lopsided_v2_test.py`.
- **T5c, top vs bottom (columns), for up/down offsets:** the same measurement run down each column of a block of lines (every 2nd column at 1 nm/px). Value = prominence-weighted mean |a| over strong column-peaks. Script: `notebooks/lopsided_columns_test.py`.

  | Beads (train) | Block after onset+50 (200 lines) | |
  | --- | --- | --- |
  | Double tip, **up/down** offset: 113, 097, 137 | **0.268, 0.284, 0.254** (from 0.006–0.053) | ✅ the 3 that T5 missed |
  | Double tip, sideways: 070 | 0.026 | caught by T5 (left/right) instead |
  | Clean 064, 094, 098 (5 nm) | 0.045–0.049 | stable |
  | Clean 069, 107, 116 (1 nm) | 0.011–0.117 | baseline block noisy (beads ~100 lines tall don't fit in lines 0–96) |
  | Blunting 025, 040, 138 | 0.034–0.070 | |
  | Fracture 036, 149 | 0.079, 0.010 | |
  | Debris 034, 044, 104, 105 | **0.198**, 0.026, 0.052, 0.096 | 034 (tripod) lopsided both ways |

  **Eryn's observation on 113:** big beads get a merged lobe on the same edge (top/bottom) of every bead, the "mitosis" shape turned 90°; **small beads** (narrower than the 25 nm offset) get a **separate or nearly separate** copy. Same scan, both regimes: offset bigger than the feature → separate copy (T4b-type signal); smaller → merged (T5/T5c).

  **Reading:** round beads are symmetric top-to-bottom (~0.05); an up/down copy makes ~0.25–0.28. At 1 nm/px use the **absolute** value (threshold ~0.18) rather than z vs lines 0–96. With T5 (left/right) + T5c (top/bottom), **all 4 bead double tips** in train are caught. Classifier use (whole scan at line 1023); for the alarm it would need the last ~200 lines at 1 nm/px.
- **T5(y)** = prominence-weighted mean of a over the last W lines (≥ 2 peaks). Direction: **up only.**
- Results (median z after onset + 50): 070 +6.5, 034 +5.1, 053 +2.5, 097/031/082 ≈ 0, 062 0, blunting/fracture ≤ +0.7 (042 −5.7), clean −1.1 to +0.7.
- Covers: beads ✅. Not gratings (flat tops), not pores (evidence in holes), not needed for thin fibres (copies separate). Bacteria untested.
- Script: `notebooks/lopsided_test.py`.

### 5.7 T7: Grating edges ✅ (gratings only)

- **When to use:** only on scans whose lines 0–96 are nearly identical to each other (stripes running down the image). Detect this from the data (e.g. median correlation between neighbouring lines in 0–96 above ~0.95), **not** from `sample_category`, which the blind test removes.
- **Per line** (trace + retrace averaged, median removed): level = midpoint of the line's own 10th and 90th percentiles; find where the line crosses it (sub-pixel): **rising** crossings = left edges of ridges, **falling** = right edges.
- **Reference:** the same crossings on the median of lines 0–96. Match each edge to the nearest reference edge of the same kind (within half a period).
- **Numbers per line:** `L` = median shift of left edges, `R` = median shift of right edges (px; negative = moved left); `depth` = 90th − 10th percentile of the line, divided by the baseline's.
- **Reading** (tested on 19 training scans):

  | Damage | L | R | depth | Examples |
  | --- | --- | --- | --- | --- |
  | Clean | 0 | 0 | 1.0 | 081, 136, 128, 023 |
  | Double tip | one of L or R ≈ offset, the other ≈ 0 | | ~1.0 | 082 (0, +21.2), 100 (+0.2, +27.6), 020 (−6.3, 0), 112 (−4.8, −1.3) |
  | Blunting / fracture | −x | +x (same size) | 0.8–1.0 | 042 (∓2.9), 035 (∓16.7), 026 (∓18.4) |
  | Debris | uneven | uneven | **0.06–0.64** | 119, 071, 041, 122, 134, 148 |

- **Detector signal:** `|L| + |R|` (any edge moving) and `1 − depth`. **Class signals:** asymmetry `|L + R| / (|L| + |R|)` (≈1 one-sided, ≈0 symmetric) and `depth`.
- **Blind spot:** an offset purely along the stripes moves no edge (065: dx = 0).
- Script: `notebooks/grating_edge_test.py`.
- **Gate that works (Adry, all 200 scans: 32/32 gratings, 0/168 others):** median correlation of lines 0–96 with their own median line > 0.95 AND the median line crosses its 10–90% midpoint ≥ 6 times AND crossing spacing varies < 10% (std/mean) AND depth/noise > 10. (Neighbour-line correlation alone passes 185/200 scans.)
- **Adry's all-scan check:** 27/32 correct; misses = 052 (invisible), 065 (offset along stripes), and 3 blunting read as debris (029, val_021: depth fell) or too small (val_034). T7b fixes the depth confusion.

**T7 in the alarm (line by line, `notebooks/grating_alarm_check.py`):** per line, the larger of the left/right edge shifts vs lines 0–96, median over the last 9 lines. **Clean gratings max 0.00–0.02 px** (023, 081, 128, 136). Double tips cross 1 px **4 lines after onset** (the 9-line median's delay): 020 (6.2 px), 082 (21.2), 100 (27.6), 112 (6.0), all on v1's miss list. Not caught: 065 (offset along the stripes, 0.26 px) and 052 (officially invisible). With Adry's gate (32/32 gratings, 0/168 others), a 1 px threshold has a ~50× margin over clean.

**T7b, change speed on gratings (answers Adry's question about 029):** because a grating is the same on every line, the edges and trench depth can be followed line by line with almost no sample noise, so **step vs ramp works here** (it failed on T1 because the sample kept changing). Change signal `c(y) = |L| + |R| + 20·(1 − depth)`, 9-line running median; `rise` = lines between reaching 10% and 90% of the final change (median of the last 100 lines). Whole-scan, at line 1023; no true onset used. Script: `notebooks/grating_speed_test.py`.

| Damage | rise | edges (asymmetry \|L+R\|/(\|L\|+\|R\|)) | depth | Scans (train) |
| --- | --- | --- | --- | --- |
| Blunting | **26–93 lines** | 0.00 | 0.31–0.97 | 026, 029, 042, 084 |
| Fracture | **0** | 0.00 | 0.91–1.00 | 035, 039, 046, 093 |
| Debris | **0** | 0.41–1.00, or symmetric with depth 0.29 (134) | 0.06–0.66 | 041, 071, 119, 122, 134, 148 |

**Grating class rule (14/14 train non-double-tip damaged gratings correct, plus the double tips above):** (1) one edge moves, the other ~0, depth ~1 → double tip; (2) else `rise` > ~10 lines → blunting; (3) else depth < 0.7 or asymmetry > 0.3 → debris; else → fracture. For instant changes, the 10% point falls exactly on the true onset line.

### 5.8 T8: Pore hole shape ✅ (pores)

- **When to use:** scans with many holes well below the surface (detect from lines 0–96, not from `sample_category`).
- **Holes per line:** trace + retrace averaged, median removed; a hole cross-section = a run of ≥ 2 pixels below `−thr`, with `thr = max(¼ × |0.5th percentile of lines 0–96|, 1 nm)`.
- **T8a, centre slide:** for each pair of neighbouring lines, match each run to the overlapping run on the next line (skip pairs whose widths differ by more than 2×, i.e. the tops and bottoms of holes); record the change in the run's centre (px). Over a block of lines: the **share of non-zero shifts with the same sign as the median**. Random = 0.5; a tilted lens on every hole → close to 1.
- **T8b, width ÷ height:** follow each hole down the lines (overlapping runs); for holes that start and end inside the block, width = widest run (px), height = number of lines; take the median. Round holes ≈ 1.
- **Results** (lines 0–96 → onset + 50 … + 250):

  | Damage | T8a same-direction share | T8b width ÷ height | Examples |
  | --- | --- | --- | --- |
  | Clean | 0.50 → 0.50 | 1.00 → 1.00 | 074, 099, 142, 123 |
  | Blunting / fracture | 0.50 → 0.50 | 1.00 → 1.00 (5 nm/px) | 037, 073, 077, 125, 131 (+ 1 nm/px scans, too few holes for T8b) |
  | Double tip, diagonal offset | **→ 0.83–0.98** | — | 047, 129, 110 |
  | Double tip, sideways / up-down | 0.50 | **→ 0.73 / 1.43** | 015 (sideways), 110 (mostly up/down) |
  | Debris | 0.50 | **→ 0.55–0.78** | 062, 076 (5 nm/px); 060, 135 too few holes |

- **Class reading:** T8a above ~0.75 → **double tip** (nothing else tilts holes). T8b away from 1 with T8a at 0.5 → double tip or debris (not yet separable). Hole count per line drops for every damage type, so it's an alarm signal, not a class signal.
- **Blind spot:** 1 nm/px pores have few, large holes; T8b needs a longer window there, and a sideways offset (088) is caught by neither.
- Script: `notebooks/pore_shape_test.py`.
- **Adry's all-scan check:** T8a share 0.50 on every clean/blunting/fracture/debris pore scan; 0.83–0.98 on 047, 110, 129. On the 170 non-pore scans only 3 reach 0.75 (one a real double tip, val_031; plus 087 fracture 0.90, 147 blunting 0.76), so it can run **without a gate** (keep the ≥ 20 matched shifts rule). T8b width ÷ height is a hint, not a rule (debris 4/5 at 0.55–0.78, but also fracture 146 0.70, double 015 0.73, blunting 121 3.0).

### 5.9 T9: Flat tops ✅ (classifier only; not gratings or pores)

- Same strong peaks and centre-of-top as T5 v2. Per peak: **flatness = (width of the run within max(3·noise, 2% of the prominence) of the top) ÷ (width 30% below the top)**. For a circular dome of any size this ratio is fixed (√(0.02/0.3) ≈ 0.26 when the 2% term applies), so blunting doesn't change it; a flat end raises it.
- **T9(y)** = prominence-weighted mean over the last W lines. Direction: **up only.**
- **Results** (median z after onset + 50, non-grating, non-pore scans): flat-ended fractures **10 of 15** above 3 (018, 030, 036, 050, 080, 086, 106, 108, 114, 149); blunting **1 of 20** (147); round fractures 0 of 5 (no flat end).
- **Not for the alarm:** clean bacteria 027 rises (rods crossed lengthwise look flat-topped); clean fibres 12–14% of lines z > 3. In the classifier (after the alarm), that doesn't matter.
- Weak on thin fibres/DNA (noise sets the top width) and bacteria; best on beads and round features. Not meaningful on gratings (always flat) or pores (no bumps).
- Script: `notebooks/flat_top_test.py`.
- **Adry's all-scan check:** reproduces train exactly (flat-ended 10/15, blunting 1/19, round 0/5); val flat-ended 2/4, blunting 0/6, round 0/2. Best on beads (4/4) and circular fibres (4/5), weak on DNA/bacteria. **Not specific on fibres:** double 061 and debris 045, 140 (plus val_007) also rise. 12 scans have too few strong bumps in lines 0–96.
- **Why debris and double tips look flat-topped on circular fibres (answer to Adry):** the "top" band is `max(3·noise, 2% of the height)`. On beads (20–36 nm tall) that's 2% of the height; on rings only 1–2 nm tall, 3·noise ≈ 0.2–0.3 nm is **11–15%** of the height (measured: 061 0.15, 045 0.12, 140 0.11). A debris lobe or second apex that sits within ~0.3 nm of the main apex draws a copy whose top falls **inside the band**, so the top run spans the bump plus its copy and reads as a plateau. A single line can't tell them apart: the dip between two merged tops is below the noise (median dip inside wide tops: 0.0 noise units for debris 045/140 **and** for flat-ended fractures 036). 061 is a special case: officially invisible (max image change 0.2 nm; its second point is 2.65 nm lower and can't reach 1 nm rings), but its main apex is 4.3 nm instead of 2, and on 1 nm rings the tight baseline turns that tiny change into z > 3.
- **Fix:** (1) trust T9 as a fracture sign only where the band is small, e.g. `band / height < 0.05` (features taller than ~6 nm: beads, bacteria-scale objects); (2) on thin features, combine with **T4b**: debris 045 and 140 have weaker-partner rates of 0.58 and 0.70, while the flat-ended fractures on thin features (086, 108, 030) all fall to ~0. **T9 up + T4b up → debris/double tip; T9 up + T4b flat → flat-ended fracture.**

### 5.9b T11: Lower-flank slope ✅ (beads: alarm and classifier; the blind-tip idea)

- **Why T1 fails on beads and bacteria (Adry: v1 misses 17/22 on each, incl. all 6 bacteria blunting):** a round tip of radius R imaging a round feature of radius Rb draws a dome of radius ≈ Rb + R, so the apparent radius ≈ Rb/2 + R. On thin fibres that is mostly tip; on beads/bacteria (Rb 15–50 nm) it is mostly **feature size**, which varies from bump to bump. Tested: T1 gated to tall scans still fires too early on bacteria blunting (022 at line 414 vs onset 705; 033: 162 vs 463; 109: 564 vs 607) and false-alarms on clean 1 nm beads (069: evidence 696).
- **Physics (blind tip reconstruction):** a bead or rod is undercut below its widest point, so the **lower part of every tall bump's image is drawn by the side of the tip**: its slope is the tip's shape, whatever the feature's size. Measure only the lower flank: per strong bump and side, horizontal distance between the 45% and 5% height crossings ÷ (0.4 × prominence) = **flank slope dx/dh**. Check: clean beads of different sizes give the same slope (069 0.48, 116 0.43, 107 0.41).
- **Block test** (lines 0–96 → onset+50 … +250, ratio after ÷ before): blunting **6/9** rise (022 ×4.2, 025 ×2.1, 138 ×2.0, 111 ×1.6, 055 ×1.4, 040 ×1.3); round fractures rise (**101 ×2.1, 124 ×1.5**); debris 034 ×2.1, 044 ×3.2, 104/105 ~×2; **flat-ended fractures don't** (114 ×0.90, 149 ×0.97: their apex radius stays 2 nm; T9 catches them); **double tips don't** (070 ×1.02, 113 ×1.06: main apex unchanged; T5/T5c catch them); clean beads/bacteria ×0.69–1.13. So T11 responds exactly to **apex-widening** damage and complements T9 and T5.
- **Line by line** (ratio = median over the last 60 lines at 1 nm/px, 30 at 5 nm/px ÷ lines 0–96): clean **beads** max 1.10–1.31 (6 scans) ✅; clean **bacteria** 027 5.3 and 130 2.2 ❌ (rods crossed at a slant have gentle 'flanks', the angle problem again), 120 1.39, 075 1.12. Damaged beads crossing 1.5 after onset: 025 (+35 lines), 138 (+34), 034 (+35), 044 (+35), 104 (+12), 105 (+16), 055 (+177), 040 (+548); crossing 1.3: 050 (+26), 036 (+62), 048 (+82). Premature: 124 at line 164 (onset 867). **Bead scans on v1's miss list caught: 025, 040, 048, 050, 055, 034, 044, 104.**
- **Gate idea (answers "can we tell beads apart?"):** the measure assumes the lower flank shows the tip, so test that assumption on lines 0–96: the spread of baseline flank slopes (90th ÷ 10th percentile). Beads 1.5–2.4 (064 2.4); the two bacteria that false-alarm are 5.2 (027) and 2.8 (130); the quiet bacteria 120, 075 are 1.5, 1.4. A cut near 2.5 keeps beads and quiet scenes, drops the failing ones. **Needs checking on all 200** (Adry).
- **Eryn's observation (124 vs 138):** round fracture 124 "gets wider suddenly, like a split, right at the onset line" (T10 found its jump at exactly line 867); blunting 138 shows no sudden change, and the beads below the onset look **"more blurry"**: you can't tell if a bead got wider because you don't know its original size (why T1 fails on beads), but the **edges** visibly soften: that's the lower-flank slope doubling (T11: 0.46 → 0.91).
- **Alarm gate, tested on all 30 clean train scans + all 34 damaged bead/bacteria train scans** (from lines 0–96 only): **median lower-flank slope < 1.2 AND spread (90th/10th percentile) < 2.5**. Tall round features have steep, consistent lower flanks drawn by the tip (median slope 0.3–1.1: beads, gratings, quiet bacteria); thin features (fibres, DNA, pores) give 2.5–87 because a 1–2 nm bump has no real lower flank; the spiky bacteria fail on spread (027: 5.2, 130: 2.86).
  - **Clean passing the gate (12: 023, 064, 069, 075, 081, 094, 098, 107, 116, 120, 128, 136): worst line-by-line ratio 1.00–1.39** (120: 1.39, 107: 1.31). All the spiky clean scans are shut out (027 5.3, 130 2.2, 091 164, 043 11.5, 118 12.8, 032 9.6, …).
  - **Damaged beads/bacteria passing the gate (24), threshold 1.4:** valid **15** (007 +14 lines, 025 +34, 034 +33, 040 +187, 044 +34, 048 +89, 050 +76, 055 +160, 070 +51, 104 +10, 105 +13, 113 +393, 117 +44, 141 +45, 149 +50); premature 4 (033, 078, 111, 124); missed 5 (036, 097, 106, 114, 137). Shut out by the gate: 004, 022, 101, 103, 115, 138; no baseline: 028, 087, 109, 127.
  - **On v1's miss list, T11 catches 12 validly:** 007, 025, 034, 040, 044, 048, 050, 055, 070, 104, 113, 149. Its 4 premature scans were already missed or premature in v1 (033, 078, 111 missed; 124 premature), and a miss and a premature alarm cost the same, so **no loss there**.
  - **Margin is thin:** clean 120 reaches 1.39. A threshold of 1.6 is safer but keeps only 007, 025, 034, 044, 070, 104, 105, 113, 141. Adry's full scoreboard (with val clean scans) should set it.
- Scripts: `notebooks/flank_test.py` (block), `notebooks/flank_alarm_check.py` (line by line, prints the gate values).

### 5.9c T10: Width jump (round fracture), partial

- Each bump compared with itself on the previous line; a fracture makes every bump widen in the same line. Found 124's fracture **exactly at its onset line 867** (z 7.8), but not 101, 012, 014, 056; blunting 025 gave a false jump (z 4.9 at line 178). Too weak alone; T11 does better. Script: `notebooks/width_jump_test.py`.

### 5.9d Sample-type recogniser ✅ (which number to trust where)

- **Why:** every classifier confusion in Adry's all-scan tests comes from a number used on a sample type it wasn't built for: T5c lopsided top/bottom on pores, bacteria and DNA (holes and rods aren't round); T8a high on bacteria fracture 087 (0.90) and blunting 147 (0.76), which would read as double tips; T9 flat tops on thin rings from merged debris/double copies; T5 v2 still 'lopsided' on 8/38 fractures (thin features, noise band). With ~30 training scans per class a model can't reliably learn sample-dependent meanings, so **switch each number off where its physics doesn't hold**.
- **Recogniser, from lines 0–96 only** (`notebooks/sample_type_test.py`): GRATING = Adry's gate (median line correlation > 0.95, ≥ 6 rising crossings, spacing of rising crossings varies < 10%, depth/noise > 10); else PORES = holes deeper than 2 nm and > 5× deeper than bumps are tall (0.5th vs 99.5th percentile); else TALL-ROUND = the T11 gate (median lower-flank slope < 1.2, spread < 2.5, ≥ 30 flanks); else THIN.
- **Check against the true labels (train, 150 scans):** gratings 24/24 GRATING (none else); pores 20/24 PORES (4 sparse 1 nm/px → THIN; none else); beads 23/24 TALL-ROUND; bacteria 9 TALL-ROUND (calm ones) / 11 THIN; fibres, DNA, mixed all 56 THIN.
- **Use:** GRATING → T7, T7b; PORES → T8a, T8b (only here); TALL-ROUND → T5, T5c, T9, T11; THIN → T4b, T4c, T1. Check before trusting: T5c on the 9 bacteria that land in TALL-ROUND (rods are naturally a little lopsided).
- **Still no physics for DNA:** v1 misses 11/14 DNA scans (all 3 DNA blunting); nothing targets DNA yet.

### 5.10 T6: Informativeness 📝

- `I(y)` = number of T1 + T3 peaks in the last W lines. If `I(y) < 3`, the line is uninformative.

### 5.11 Classifier numbers test (damage type at line 1023)

**Setup.**
- 24 training scans, 6 per damage type.
- The alarm is simulated at **true onset + 50** (the real classifier only knows its own alarm line); only lines after it are used, compared with lines 0–96.
- Script: `notebooks/class_features_test.py`; raw results in `cache/clean_figs/class_feats.csv` (untracked).
- Trace and retrace are **averaged** before finding peaks: this cancels parachuting and removes most noise peaks.

| Number | Blunting | Fracture | Double tip | Debris | Verdict |
| --- | --- | --- | --- | --- | --- |
| **rad**: bump-radius rise (T1, z) | 14.5, 0.1, 58, 58, 13.5, 57 | 1.6, 7.2, 18.5, 128, 8.6, 279 | 0.5, 1.5, 16.7, 9.5, 1.4, 1.8 | 0.4, 15.3, −2.0, 1.1, 1.4, 101 | ✅ **best: splits {blunting, fracture} from {double tip, debris}** |
| **lop**: lopsidedness rise (T5, z) | −4.9, −0.6, 3.0, (46*), −0.9, 1.0 | −0.9, 0.9, 0.7, 4.5, −0.9, 4.1 | **9.5**, 0.0, −2.7, 1.5, 0.8, 0.4 | **5.1**, 0.1, –, 0.3, 0.0, 0.8 | ⚠️ strong only on bead samples (070, 034) |
| **step**: share of the rise reached in the first 30 lines after the alarm | 0.30, –, 1.14, (96*), 0.45, 1.05 | 0.00, (12*), 0.71, 0.21, 0.96, 0.43 | – | – | ❌ doesn't separate fracture from blunting (by alarm + 50, many blunting tips have already finished blunting) |
| **ghost**: share of features with a partner at one offset (T4) | 0.02–0.16 | 0.03–0.30 | 0.04–0.40 | 0.02–0.25 | ❌ doesn't separate (see section 3) |
| **hole**: narrowest-hole change (T3, z) | mixed | mixed | 070 −7.6, 082 −8.7, others mixed | mixed | ❌ not by itself |
| **mis**: mismatch change (T2, z) | ~0 | ~0 | ~0 | ~0 | ❌ no class information |

\* unreliable: too few strong peaks after the alarm (022) or a near-zero denominator (077).

**Findings.**
1. **One physics fact does most of the work.** Blunting and fracture change the **apex itself**, so the sharpest features get wider (radius z ≈ 7–280). A double tip or debris adds an extra point or lump but usually leaves the **main apex sharp**, so the narrowest features stay narrow (z ≈ 0–2). With a cut at z ≈ 5, **18 of 24** scans land in the right pair of classes. The exceptions are themselves physical: 101 (fracture on bacteria: evidence in gaps), 011 (blunting on DNA ring: ring trap), 082 (grating shelf widens features), 031 (fibres), 062 and 007 (large debris lumps widen features).
2. **Within each pair, none of our numbers separates reliably** (blunting vs fracture, double tip vs debris). That is what a learned model may still find by combining them, or it needs new numbers.
3. This supports Adry's finding: hand-written rules on these numbers would be weak. **The numbers are still the model's inputs.** Recommended: give the model `rad`, `lop`, `hole`, `ghost`, `step` (log or clip the large values) and let it weigh them.

---

## Appendix A. Observations by damage type (from the scan viewer)

Unchanged notes from looking at the scans, kept for reference and for the video. Scan numbers are `scan_train_XXX`.

### Blunting (class 1)

#### Blunting: scan_train_011 (1 nm/px)
- Onset / first visible / max image change: onset 332, visible from 343, max change 5.73 nm (well above the 0.3 nm invisible limit).
- Tip settings: radius grows from 2 nm to 13.8 nm at 0.074 nm per line, so it keeps blunting for about 159 lines (until about line 490).
- What changes: by eye, almost nothing, even at onset+100 (line 432). By then the tip radius is about 9.4 nm (2 + 0.074 × 100), but the features here are only about 2 nm tall, so each edge widens by only about 3 pixels, hidden in the noise (about ±0.3–0.5 nm).
- Where it shows best: tall, steep features. Short blobs barely change, because only the very end of the tip touches them.
- How fast: gradual; no sudden change at any one line.
- 1 nm vs 5 nm: compared with scan_train_042 (5 nm/px), blunting here is far harder to see, even though the pixels are smaller. The features here are short (about 2 nm) and the tip only reaches 13.8 nm; in 042 they are about 30 nm deep and the tip reaches 23.2 nm. Feature height and tip size matter more than pixel size.
- Shows in trace − retrace? No. Nothing changes at the onset, as expected: a blunt tip affects both passes equally, so the difference cancels it.
- Could be confused with (traps): a large ring-shaped feature starts at about line 320, almost the same line as the damage. The sample changes at the same time as the tip. (The dark bands beside the ring are only from the viewer's per-line levelling, not real.) Also: consecutive lines cross different features (line 329 crosses the top of the ring, line 432 its two arms), so before/after comparisons on single lines are unreliable; compare the same kind of edge over many lines.
- Tip number idea: track the steepness (or width) of the steepest edges over recent lines. After blunting it can only get worse, whatever the sample does.
- Figure 2 (zoom, lines 232–432; the picture is stretched about 5× up and down, so round blobs look like tall ovals): the ring dominates (top from about line 310, arms continue below 432). Small blobs above and below the onset look broadly similar; maybe slightly fuzzier near the bottom, but not reliable by eye. Trace − retrace: horizontal stripes only, no change at line 332.
- Figure 3 (single lines): line 232 (blue) is mostly flat with one small bump about 1 nm high (columns ~490–530); line 329 (orange) crosses the top of the ring, a wide flat plateau about 1.8 nm high (columns ~420–560); line 432 (green) crosses the two arms of the ring, two bumps about 2 nm high (columns ~300–330 and ~600–650). No clear widening visible, because the three lines cross different features and the expected widening (~3 px per edge) is within the noise.

#### Blunting: scan_train_042 (5 nm/px, grating)
- Onset / first visible / max image change: onset 160, visible from 161, max change 28.10 nm.
- Tip settings: radius grows from 2 nm to 23.2 nm at 0.206 nm per line, so it keeps blunting for about 103 lines (until about line 263), then stays the same.
- Sample: a grating (tall ridges and trenches in a regular comb pattern, computer-generated). The trenches are about 30 nm deep with near-vertical walls.
- What changes: square trenches turn into V shapes. Flat trench bottoms become points, trenches look narrower at mid-height, ridges look wider. The total depth stays about 30 nm: the tip still touches the bottom at the centre of each trench, because these trenches are wide (about 75 nm). On narrower or deeper trenches a blunt tip would stop reaching the bottom.
- Where it shows best: deep, narrow trenches between tall, steep features.
- How fast: gradual, line by line, matching the tip's growth; stable after about line 265 (the tip settings say blunting stops at about line 263).
- 1 nm vs 5 nm: very clear even at 5 nm/px, because the features are tall and the tip grows large. See the comparison in the scan_train_011 entry.
- Shows in trace − retrace? Yes, but only indirectly. Before the damage there are vertical lines at every trench edge: feedback lag ("parachuting"). This scan's label has parachute_nm_per_px = 7.6, so the tip can drop at most 7.6 nm per pixel and lags on the 30 nm walls, on opposite sides for trace and retrace. From about line 180 these lines break into short bursts (around lines 190–210, 220–235, 250–260) and then vanish, because the blunt tip sees gentler walls and no longer needs to drop that fast. (Why they come in bursts is a guess, not checked: the wall slope may now be close to the 7.6 nm/px limit, so small line-to-line changes switch the lag on and off.) So on steep samples, trace/retrace mismatch goes DOWN after blunting.
- Could be confused with (traps): in Figure 3 the line after the damage (line 260) looks shifted down by about 5 nm. That is only the viewer's per-line levelling (the ridges now take up more of the line, which changes its average height), not a real change.
- Tip number idea: width of the trenches at half depth, or how flat or pointed the trench bottoms are. Both get worse after blunting and can't recover.

#### Blunting quick skims (Figure 1 only)

| Scan | Sample | nm/px | Tip change | Max change | Visible by eye? | What it shows |
| --- | --- | --- | --- | --- | --- | --- |
| scan_train_022 | bacteria (big rods top and bottom, empty band lines ~400–850) | 1 | 2 → 33.4 nm at 0.64 nm/line (full by ~line 754) | 23.82 nm | Only from line ~846 | Onset 705 falls in the empty band, so nothing changes until the next feature (first visible 846). The tip is already fully blunt when it reaches the bottom rod, so the change appears as a step. Trace − retrace: parachuting lines on the upper rods (before), none on the lower rod (after). |
| scan_train_053 | linear fibres (~2 nm tall) | 1 | 2 → 33.4 nm at 0.146 nm/line (full by ~line 523) | 2.64 nm | Yes | Fibres get gradually thicker down the image: ~5–8 px above the onset, medium around lines 350–450, ~20–25 px near the bottom. A clear ramp. Trace − retrace: nothing. |
| scan_train_040 | beads | 5 | 2 → 25.6 nm at 0.113 nm/line (full by ~line 584) | 26.72 nm | Yes | Beads look bigger and rounder, growing for ~200 lines (clearly larger discs by ~550–600). Trace − retrace: bracket-shaped parachuting arcs around beads above the line get fewer and fainter below and are almost gone by ~600. |

Lessons from the blunting skims:
- Detection delay depends on the sample: if damage starts over an empty area, nothing can be seen until the next feature (022: 141 lines). Some latency is unavoidable.
- Blunting is not always a ramp: if the tip blunts over an empty area, the next feature shows it already fully blunt, as a step (022). So "ramp = blunting, step = fracture" is not fully reliable; the classifier should also use how much the tip changed and the shape of features.
- Width changes are visible even when height barely changes (053: 2.64 nm max change).
- Parachuting mismatch drops as the tip blunts on samples with tall, steep features (040, like 042).

### Fracture (class 2)

Fracture comes in three versions in the training data (from tip_params): radius step (tip suddenly rounder, 10–40 nm; 11 scans), plateau only (same radius but the end chopped off flat; 10 scans), both (9 scans). Some fracture scans barely change the image (scan_train_012: 0.9 nm; scan_train_006: 1.9 nm).

#### Fracture: scan_train_101 (1 nm/px, bacteria, radius step)
- Onset / first visible / max image change: onset 368, visible from 368, max change 31.51 nm.
- Tip settings: radius jumps from 2 nm to 37.4 nm at line 368; no flat end (plateau 0).
- Sample: bacteria (tall, smooth, rod-shaped objects, computer-generated); rods about 65 nm from base to top with near-vertical walls at their base.
- What changes: near-vertical walls at the base of the rods disappear; the sides become smooth curves (largely the shape of the 37 nm tip itself). The gap between two neighbouring rods becomes a narrow notch, because the blunt tip can't fit between them.
- Where it shows best: the tall, steep sides of the rods and gaps between rods. The smooth tops barely change.
- How fast: sudden. The rod outlines jump sideways from one line to the next at line 368 (clearest in the Figure 2 zoom).
- 1 nm vs 5 nm: (compare with scan_train_077 at 5 nm/px)
- Shows in trace − retrace? Yes, very clearly but indirectly: curved lines along the rod edges (blue on left edges, red on right edges) stop dead at line 368, and the lower rod (after the onset) has none. These are parachuting tails: this scan has parachute_nm_per_px = 2.0, so the sharp tip lags on the steep sides; the blunt tip can't follow them, so the lag (and the mismatch) vanishes in one line.
- Could be confused with (traps): the curved background in Figure 3 is the viewer's levelling pulled by the tall rods, not real. The three lines cross different parts of the rods, so compare shapes (vertical walls versus round sides), not heights.
- Tip number idea: the steepest slope on each line (how vertical the steepest wall is): drops suddenly at a fracture. Also: parachuting mismatch along tall edges drops suddenly. Fracture looks like blunting but as a single step, so the detector should look for a step change, and the classifier can use step versus ramp to tell fracture from blunting.
- Note: bacteria are not always hard. These rods are tall with steep sides, so the fracture is very clear; the difficulty is probably on smooth tops, where nothing changes.

#### Fracture: scan_train_077 (5 nm/px, pores, flat end only)
- Onset / first visible / max image change: onset 392, visible from 392, max change 28.61 nm.
- Tip settings: radius stays 2 nm, but at line 392 the end is chopped flat, plateau radius 14.1 nm (a flat disc about 28 nm wide, about 6 pixels at 5 nm/px).
- Sample: pores (a flat surface with many small holes, computer-generated); holes about 4–22 nm deep, about 10–15 pixels wide.
- What changes: holes shrink or vanish. Above the onset there are many holes, including large ones; below it, fewer and smaller holes, many just thin slits or dots. A hole narrower than the flat end gets bridged over and looks like flat surface.
- Where it shows best: small and narrow holes.
- How fast: sudden, at the onset line (clearest in the Figure 2 zoom).
- 1 nm vs 5 nm: very clear at 5 nm/px, because the flat end (about 6 pixels) is wider than many holes. Compared with scan_train_101 (1 nm/px): both very clear, because the change is large.
- Shows in trace − retrace? No. Only horizontal stripes, the same before and after (this scan has parachute_nm_per_px = 5.8, but the holes show no visible tails). So mismatch can't be relied on.
- Could be confused with (traps): hole density varies naturally across a pore sample, so a clean region with fewer holes could fool a "count the holes" number. Check this in the clean-scan skims. The three lines in Figure 3 cross different holes, so one line alone proves little.
- Tip number idea: width of the narrowest hole seen over recent lines (can only grow after damage), or number of small holes per line (drops suddenly at a fracture). Steepest slope may not work here: the flat-ended tip keeps its sharp 2 nm edges, so walls can stay steep.

#### Fracture quick skims (Figure 1 only)

| Scan | Sample | nm/px | Tip change | Max change | Visible by eye? | What it shows |
| --- | --- | --- | --- | --- | --- | --- |
| scan_train_006 | DNA (thin strands, loops, hollow triangle outlines) | 1 | flat end 13.8 nm, radius stays 2 nm | 1.87 nm | Yes, clearly | Thin strands become fat; hollow triangles become solid blobs. Clearest on features crossing the onset line (right edge ~col 960, strands near cols 640 and 730). Tiny height change but huge width change (flat end about 28 px wide). |
| scan_train_056 | linear fibres (straight thin rods) | 1 | radius 2 → 25.8 nm | 2.39 nm | Yes | Fibres become clearly thicker below the line (best on the fibre crossing the line at col ~200). Fibres lying along the scan lines (e.g. near line 930) widen up/down, across lines, not within a line. |
| scan_train_018 | circular fibres (small rings) | 5 | radius 31.5 nm + flat end 10.6 nm | 3.00 nm | Yes, very | Thin rings become thick and bold exactly at the line. The darker background below is only the display's colour scale. |
| scan_train_035 | grating | 1 | radius 23.1 nm + flat end 11.7 nm | 29.01 nm | Yes, very | Trenches suddenly narrow from about 50 px to about 20 px at exactly line 306. Trace − retrace: strong parachuting lines at trench edges above the line become much fainter below. |

Lessons from the skims:
- A small "max image change" does not mean hard to see. It measures height; thin features (DNA, fibres) are only about 2 nm tall, but their width can change by 20–30 px. Measure widths, not heights.
- All four show the change as a single step at the onset line, never a ramp.
- Widening happens in both directions: within a line (features crossing at an angle) and across lines (features lying along the scan direction). Measure widths along a line and across recent lines.
- Trace − retrace showed nothing in 3 of 4 skims; only the tall, steep grating (035) changed (mismatch dropped).

### Key physics so far: bumps grow, holes shrink

An AFM image is the surface "dilated" by the tip: bumps look wider and holes look narrower, and a damaged tip makes both effects stronger.
- Bumps, ridges and rods get wider (scan_train_042, scan_train_101).
- Holes and gaps get narrower or vanish (scan_train_077; also the trenches in scan_train_042 and the gap between rods in scan_train_101).
- So a good tip number watches both: the narrowest bump AND the narrowest hole/gap over recent lines. After damage neither can get narrower again, whatever the sample does.
- Blunting is gradual (a ramp); fracture is a single step. The classifier can use ramp versus step.
- Trace − retrace only changes indirectly, and only on samples with tall, steep features (parachuting tails vanish after damage). It showed nothing on DNA (011) or pores (077).

### Double tip (class 3)

A double tip draws a fainter ghost copy of each feature, shifted by the gap between the two tip points (offset in tip_params: sideways Δu, up/down Δv, depth Δz below the main point; divide by the pixel size for pixels/lines).

Officially invisible training double tips (change under 0.3 nm, first visible = -1): no detector can catch these, but they still count as missed.

| Scan | Sample | Δz (depth) | Change | Most likely reason |
| --- | --- | --- | --- | --- |
| scan_train_003 | DNA | 2.7 nm | 0.0 nm | Too deep: DNA is only about 2 nm tall, the second point never touches |
| scan_train_061 | circular fibres | 2.6 nm | 0.2 nm | Too deep: fibres about 2–3 nm tall |
| scan_train_102 | circular fibres | 3.0 nm | 0.0 nm | Too deep |
| scan_train_052 | grating | 2.5 nm | 0.0 nm | Offset purely up/down (0, 21 nm); if the ridges run up/down the image like the other gratings, the ghost lands on the ridge itself (not checked) |

Rule: a double tip only shows where the sample has features taller than Δz AND that vary in the direction of the offset.

#### Double tip: scan_train_070 (1 nm/px, beads, offset mostly sideways)
- Onset / first visible / max image change: onset 403, visible from 432, max change 34.33 nm.
- Tip settings: second point 18 nm sideways and 8 nm up/down from the main one, 1.3 nm lower, radius 3.4 nm. At 1 nm/px: about 18 px sideways and 8 lines up/down.
- Sample: beads (round bumps about 25–35 nm tall).
- What changes: below the onset almost every bead looks like two overlapping discs, always shifted the same way (about 20 px sideways, slightly up/down). Clearest in Figure 1 on the pairs at columns ~740, ~600, ~420 and ~150. In a single line (Figure 3, line 503) the ghost merges into the real bead as a shoulder on one side (kink around column ~245); the bead before the onset (line 303) is a smooth single dome.
- Where it shows best: tall, isolated features. Flat areas show nothing.
- How fast: appears at once (a step), but only once the tip passes over a feature: no beads in lines 403–432, hence first visible 432.
- 1 nm vs 5 nm: both very visible (see scan_train_097 at 5 nm/px). Tall features and a shallow second point matter more than pixel size.
- Shows in trace − retrace? No. Both passes use the same double tip, so the ghost cancels.
- Could be confused with (traps): real touching pairs of beads. One pair proves nothing; every bead having a twin at the same offset can only be the tip. In the Figure 2 zoom some small lobes near the bead at column ~250 may be real small beads.
- Tip number idea: ghost score = how strongly each line (or recent lines) resembles a shifted copy of itself at one fixed offset, compared with the scan's own first ~96 lines. In a single line: a shoulder or second bump at a fixed distance (about 18 px here) next to every bump.

#### Double tip: scan_train_097 (5 nm/px, beads, offset mostly up/down)
- Onset / first visible / max image change: onset 363, visible from 363, max change 42.51 nm.
- Tip settings: second point 40 nm up/down and 5 nm sideways, 1.1 nm lower, radius 5.1 nm. At 5 nm/px: about 8 lines up/down and 1 px sideways, so the ghost sits almost directly above or below each bead.
- Sample: beads (many small round bumps about 12–35 nm tall).
- What changes: below the onset most beads look like vertical pairs (a bead with a copy just above or below, like a snowman), plus small extra dots; the same up/down shift on every bead, starting exactly at the line. Clear in Figures 1 and 2 (e.g. columns ~300, ~200, ~770 in the zoom).
- In single lines (Figure 3) the ghost is weak and confusing: after the onset, line 463 shows small narrow spikes (~4 nm at columns ~150, ~370, ~555), where the line clips the edge of a ghost bead whose real body is 8 lines away, and a bump with a shoulder at ~620. But line 263 (before the onset) already has a lumpy double bump at ~655 from two real touching beads.
- Where it shows best: tall, isolated features, compared across lines.
- How fast: a step at the onset (beads everywhere, so visible at once).
- 1 nm vs 5 nm: very visible even at 5 nm/px (tall beads, shallow second point).
- Shows in trace − retrace? No. Small bracket-like arcs around beads (parachuting tails at bead edges) appear both before and after the onset.
- Could be confused with (traps): real touching beads already look like doubles in single lines. Only a copy at the same offset on every bead proves a double tip.
- Tip number idea: across-lines ghost score: compare each line with the line about Δv lines earlier (8 here), at small sideways shifts, minus the normal similarity between nearby lines measured on the scan's first ~96 lines. A within-line check alone misses up/down ghosts; this scan shows why.

#### Double-tip quick skims (Figure 1 only)

| Scan | Sample | nm/px | Offset (sideways, up/down, depth) | Max change | Visible by eye? | What it shows |
| --- | --- | --- | --- | --- | --- | --- |
| scan_train_004 | bacteria (large smooth blobs, ~100 px) + rods | 5 | 0, 20 nm (4 lines), 1.7 nm | 11.12 nm | No | The copy is shifted only 4 lines, so it lands almost entirely inside each big blob; blobs just look about 4 lines taller. Max change happens only at blob edges. Trace − retrace: arcs at bacteria edges before and after (parachuting), unrelated. Hard case. |
| scan_train_082 | grating (ridges running up/down) | 1 | 21, 22 nm, 2.3 nm | 9.71 nm | Yes, very | Each trench suddenly gets a shelf (~20 px wide) on one side: the ghost of the neighbouring ridge shifted 21 px sideways, slightly lower. Only the sideways part shows; the up/down part lands on the same ridge, except near the ridge ends (~line 1000) where the shelves stop ~22 lines early. Confirms why scan_train_052 (purely up/down offset on a grating) is invisible. |
| scan_train_031 | linear fibres (~2 nm tall) | 1 | 36, 15 nm, 1.0 nm | 1.43 nm | Yes, subtle | Below the line several fibres get a fainter parallel twin about 36 px to one side (clearest around cols 720–900 / lines 760–860, cols 250–430 / lines 930–990, cols 90–150 / lines 640–770). Twins are faint because the ghost is only ~1 nm high. Trap: a dimmer real fibre exists above the line (cols ~700–830, lines ~130–300). |

Lessons from double tips:
- The ghost is a copy at the same offset on every feature. One pair or one faint parallel line proves nothing (real touching beads, real dimmer fibres); the same offset everywhere does.
- A ghost only shows where the sample has features taller than the second point's depth (Δz), and only in the directions where the sample changes (on stripes, only the part of the offset across the stripes).
- A ghost is easy to see only when its offset is large compared with the features: small, separated features (beads, fibres) show twins; big smooth objects (bacteria, 004) hide them.
- Up/down ghosts are clear in the 2D image but weak and confusing in single lines (097), so the ghost score must also compare across lines.
- Appears as a step at the onset, but only once the tip passes a feature (070: no beads in lines 403–432, so first visible 432).
- Trace − retrace never shows a double tip.

### Debris (class 4)

From the simulator code (code/simulator/tips.py, DEBRIS_CATALOG): there are 10 debris shapes (tapered_cluster, fork, crescent, tripod, comb, bent_needle, cross_flake, knotted_chain, faceted_plate, satellite_grain). Each is a set of 3–5 lumps ("lobes") stuck to the tip: one becomes the new end of the tip (at the tip's position, 0 nm lower), the others sit up to about 60 nm away and 0.2–2.3 nm lower. Each lump is an elongated (oval) rounded shape, often rotated, and much rounder than the 2 nm tip. So debris should look like a mix of what we have already seen: widening that differs by direction (an oval, rotated tip end) plus extra ghost copies (the other lumps). Once picked up it stays for the rest of the scan.

#### Debris: scan_train_034 (1 nm/px, beads, tripod)
- Onset / first visible / max image change: onset 708, visible from 708, max change 41.02 nm.
- Debris shape: tripod = three lumps: one at the tip's position, one 32 nm sideways, one 15 nm sideways and 30 nm up/down; a triangle about 32 nm across (about 32 px at 1 nm/px).
- Sample: beads (round bumps up to about 30 nm tall).
- What changes: below the onset each bead becomes a cluster of three overlapping discs in a triangle (two side by side, one below), the same arrangement every time. Clearest at columns ~920 (line ~740), ~230 (~860), ~340 (~900), ~760 (~850). Big beads become wide, lumpy clusters. Each bead acts as a stamp that prints the tip's shape.
- Where it shows best: small, isolated, tall features (beads), in the 2D image.
- How fast: a step at line 708. In the zoom, the bead crossing the line at column ~340 changes from a single oval into a wide double shape, and the bead at ~500 continues below as a separate copy.
- 1 nm vs 5 nm: (compare with scan_train_062 at 5 nm/px)
- Shows in trace − retrace? Yes, indirectly: bracket-shaped parachuting arcs around beads above the line are gone below it (the rounded debris lumps can't follow steep bead walls).
- Figure 3 (single lines): line 608 flat (no beads); line 705 two clean single domes (17 and 32 nm) with steep sides; line 808 one wide rounded dome (~23 nm). Single lines show little; the triangle pattern only shows in 2D.
- Could be confused with (traps): real bead clusters in clean samples. Only the same triangle repeated on every bead proves debris.
- Tip number idea: ghost score at several offsets (lights up at two or more offsets at once); lopsidedness (features grow in the same direction every time); parachuting mismatch drop on tall, steep samples.
- How to tell debris from other damage: vs double tip, more than one ghost offset at once and the copies are fat, rounded lumps; vs blunting/fracture, copies appear, not just widening. Appears as a step, like fracture and double tip.

#### Debris: scan_train_062 (5 nm/px, pores, tapered cluster)
- Onset / first visible / max image change: onset 274, visible from 274, max change 28.71 nm.
- Debris shape: tapered_cluster = 5 lumps; the biggest an elongated oval about 48 × 20 nm (about 10 × 4 px at 5 nm/px); the others up to about 50 nm away.
- Sample: pores (flat surface with holes up to about 19 nm deep).
- What changes: above the onset many large, deep, dark holes; below it holes suddenly become small, faint and shallow (orange dots), slightly stretched, and many disappear. The fat debris lumps can't get into narrow holes and bridge over them.
- In single lines (Figure 3): before the onset (lines 174, 271), clean V-shaped holes up to 15–19 nm deep; after (line 374), mostly flat, one wide hole at column ~50 with a jagged, lumpy bottom (three dips: about −14, −10, −13 nm), plus a few tiny dips. Several lumps touch the bottom at different spots, giving several dips: the "several copies" signature of debris inside one hole.
- Where it shows best: narrow holes.
- How fast: a step at line 274.
- 1 nm vs 5 nm: clear at 5 nm/px because the biggest lump (~10 px) is wider than many holes. Compared with scan_train_034 (1 nm/px, beads): the copies are much clearer on bumps than on holes.
- Shows in trace − retrace? No.
- Could be confused with (traps): on holes, debris looks a lot like the flat-ended fracture (scan_train_077): holes shrink or vanish suddenly. Risk for the classifier. What can tell them apart: debris leaves lumpy, multi-dip, lopsided shapes; a flat-ended fracture leaves flat or smooth ones.
- Tip number idea: same as scan_train_034 (ghost score at several offsets, lopsidedness), plus "narrowest hole" from the fracture section; and the bumpiness of hole bottoms (number of dips per hole).

#### Debris quick skims (Figure 1 only)

| Scan | Sample | nm/px | Debris shape | Max change | Visible by eye? | What it shows |
| --- | --- | --- | --- | --- | --- | --- |
| scan_train_002 | DNA rings | 5 | cross_flake (long thin lumps, ~50 nm, pointing sideways and up/down) | 3.06 nm | Can't tell | Onset 139 is very early; only a few partial rings above the line, so too little "before" to compare. Rings below look thick and bold (~12–15 px), probably partly debris, but not provable by eye. Trace − retrace: nothing. |
| scan_train_028 | bacteria (very large rods; empty band lines ~460–750) | 1 | fork (lumps ~22 nm apart) | 72.64 nm | Subtle | Copies merge into the large rods; only visible as lumpy, double-rounded outlines at rod ends/edges (lower rod's right end cols ~520–600, lines ~750–850; bulge on the right rod's edge just below the line). Big change but only in thin strips along edges. Trace − retrace: nothing. |

Lessons from the debris skims:
- Early onsets on sparse samples leave a weak "normal" reference (the detector compares with the first ~96 lines): hard case (002).
- Big smooth objects hide debris copies; the evidence is only at edges (028), as with double tips (004).
- Empty areas give the detector nothing: the detector should know when a line is uninformative and wait rather than decide (informativeness number).

### Clean (class 0): things that are NOT damage but could cause false alarms

Why this matters: τ (the alarm threshold) is set from the 3rd-highest peak score on the 40 clean scans. One loud clean scan pushes τ up and makes us slow on every damaged scan. So anything below is a trap to design around, not just ignore.

#### scan_train_010: 1 nm/px, real (experimental) DNA rings, clean

- **Sample:** DNA minicircles (about 2–2.5 nm tall, edges about 10 px wide) plus many small dots (about 0.5 nm). Real data, so noisier than the simulated scans.
- **Fig 1, dark "shadow" bands:** dark horizontal streaks run sideways from the tall rings (e.g. lines 200–230, 470–520, 750–800). This is the per-line levelling again (same as scan_train_011): a ring in the line pulls the fitted background up, so the rest of that line looks lower. Not damage. It comes and goes with the rings, so any per-line height statistic will jump around on clean data.
- **Fig 1, one-line glitches:** a bright white streak at about line 610 (left edge, columns 0–100, with a faint tail to column 800), plus small white "tails" next to rings at about lines 30 and 640. Each lasts 1–2 lines and then the image returns to normal. On real data the tip can briefly catch or skip. **Trap:** a detector that reacts to a single line would alarm here. Damage persists; glitches don't. CUSUM helps, but one huge spike can still add a lot, so robust z-scores should be capped (clipped) before adding.
- **Fig 1/2, trace − retrace:** strong line-to-line banding all the way down (some lines all red, some all blue) with no trend. Real data mismatch is noisy line by line. **Trap:** the mismatch tip number needs a long baseline (lines 0–96) and robust statistics (median/MAD), and should look for a sustained shift, not single-line values.
- **Fig 2:** small dots look stretched downwards, but that is only the ~5× vertical stretch of the zoom. Not drift.
- **Fig 3, width trap:** the same DNA strand gives very different bump widths on different lines (about 10 px at line 500, column 230; about 50 px at line 200, column 770) because the scan line cuts the ring at different angles. Where a line runs along a strand, the bump is wide even with a perfect tip. **Lesson:** a width tip number must use the narrowest bumps (low percentile), never the average or the widest. That matches what the damaged scans showed.
- **Fig 3, slow baseline drift:** line 500 slopes down about 1 nm across the line even after levelling (bow removal misses it). Small but real. Not damage.
- **Content changes:** the number of rings per line varies a lot (0 to 3), so "how much is in this line" changes from line to line. Same informativeness issue as the sparse damaged scans: lines with no rings tell us almost nothing about the tip.

#### Clean skims (rendered by Claude with the same viewer code, figures in `cache/clean_figs/`)

Numbers are medians over lines 0–96 / 400–600 / 900–1023. "Mismatch" = mean |trace − retrace| after removing each line's median. "Roughness" = mean |height step between neighbouring pixels| of the levelled line.

| Scan | nm/px | Sample | Mismatch (start / mid / end) | Roughness (start / mid / end) | What could fool us |
| --- | --- | --- | --- | --- | --- |
| 010 | 1 | real DNA rings | 0.060 / 0.060 / 0.060 | 0.104 / 0.089 / 0.097 | See detailed notes above: one-line glitches, shadow bands, angle-dependent widths. |
| 013 | 1 | mixed scene (blobs, hexagons, squares, triangles, a long rod, DNA-like loops) | 0.086 / 0.086 / 0.086 | 0.097 / 0.116 / **0.137** | **The sample changes completely down the image**: big round blobs at the top, a long diagonal rod in the middle, sharp triangles/stars at the bottom. Roughness rises **about 40% with no damage**, just because more edges appear. Tall objects also wreck the per-line levelling (line 800's background swings ±4 nm). |
| 027 | 1 | bacteria (rods 30–50 nm tall) | 0.090 / 0.089 / 0.090 | 0.138 / 0.163 / **0.195** | Roughness rises **about 40% with no damage** (more rod in the lower lines). Levelling is meaningless here (background slopes of ±30 nm). Parachuting arcs in trace − retrace appear **only at rod ends** (lines ~90–190, ~800–900) and are absent between, so arcs come and go with the sample, not the tip. Their absence is not damage. |
| 074 | 5 | pores | 0.138 / 0.136 / 0.136 | 0.325 / 0.292 / 0.300 | **Hole depth varies from 2 to 24 nm with a perfect tip**: small pores are shallow because even a sharp tip can't reach their bottom at 5 nm/px. So "a shallow hole" alone is not damage; only a hole that **got** shallower/narrower compared with similar holes earlier is. Number of holes per line also varies (about 5 to 15). |
| 081 | 5 | grating (stripes along the slow-scan direction) | 0.262 / 0.262 / 0.262 | 0.828 / 0.829 / 0.828 | Nothing: every line is the same, so the statistics are perfectly flat. The easiest clean case. Any change here would be real (but remember a double tip offset along the stripes is invisible). |

**Clean-scan lessons (for the definitions):**
1. **The mismatch number was rock-steady on all 5 clean scans** (start, middle and end equal to 2 decimal places), even on real data and on bacteria. That makes it a good, low-false-alarm tip number on clean scans, as long as single-line spikes are capped.
2. **Raw roughness is a false-alarm machine:** it drifted up 40% on two clean scans (013, 027) purely because the sample changed. Never use raw roughness alone. Either divide by how much is in the line (the informativeness number) or compare like with like (the same kind of feature earlier in the scan).
3. **Content-normalised shape numbers beat whole-line numbers.** Width of the narrowest bump/hole, edge steepness, ghost score: these measure the tip on each feature, so they don't care how many features are in the line.
4. **Absolute values mean nothing; only change vs the same scan's lines 0–96 counts.** 081's mismatch (0.26) is 4× 010's (0.06) and both are clean. Every tip number must be a robust z-score against the scan's own baseline.
5. **Sample changes are slow and patchy; damage is a lasting change from one line onwards** (step for fracture/debris/double tip, ramp for blunting). A rise that comes and goes as objects enter and leave is the sample.
6. **Levelling breaks on tall samples** (013, 027): measure shapes (widths, slopes, ghost offsets) on the raw line or a locally levelled window, not heights after whole-line levelling.

---

## Appendix B. Files

| File | What it is |
| --- | --- |
| `notebooks/02_scan_viewer.ipynb` | Adry's viewer: whole scan, zoom around the onset, single lines |
| `notebooks/tip_number_tests.py` | T1/T3 test (trace only) |
| `notebooks/lopsided_test.py` | T5 test |
| `notebooks/ghost_copy_test.py` | T4 copy count (counts noise: kept for reference only) |
| `notebooks/class_features_test.py` | All classifier numbers on averaged lines |
| `notebooks/grating_edge_test.py` | T7 grating edges and trench depth |
| `notebooks/pore_shape_test.py` | T8 pore hole tilt and width ÷ height |
| `notebooks/lopsided_v2_test.py` | T5 v1 vs v2 (centre of the top) |
| `notebooks/flat_top_test.py` | T9 flat tops |
| `notebooks/grating_speed_test.py` | T7b change speed on gratings |
| `notebooks/grating_alarm_check.py` | T7 line by line (alarm check) |
| `notebooks/sample_type_test.py` | Sample-type recogniser (GRATING / PORES / TALL-ROUND / THIN) |
| `notebooks/lopsided_columns_test.py` | T5c top/bottom lopsidedness (up/down offsets) |
| `notebooks/ghost_side_test.py` | T4b weaker-partner rate (fibres, DNA) |
| `notebooks/ghost_persist_test.py` | T4c parallel partners only (alarm-quieter T4b) |
| `notebooks/flank_test.py`, `notebooks/flank_alarm_check.py` | T11 lower-flank slope (block and line by line) |
| `notebooks/width_jump_test.py` | T10 width jump (partial) |
| `notebooks/tall_t1_check.py` | T1 gated to tall scans (fails: recorded) |
| `notebooks/alarm_check.py` | T4b and T8a line by line on clean scans (alarm safety check) |
| `notebooks/signed_shift_test.py` | T5s signed shift on bacteria (failed; kept for reference) |
| `cache/clean_figs/` (not in git) | Clean-scan figures, the 082 shelf figure, raw classifier results |

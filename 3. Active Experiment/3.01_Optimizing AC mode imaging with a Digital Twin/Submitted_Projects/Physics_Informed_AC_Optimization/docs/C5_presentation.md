# Challenge 5: tip radius from any sample (summary slides)

**1. Problem**
- Estimate the tip apex radius (2-100 nm) on an unknown sample, without reading any hidden setting.
- Signal: MinForce, the most attractive force per oscillation, which grows with R.

**2. Where the original method failed** (reproduced exactly)
- Small tips on rough samples: -27 % and -30 % on the benchmark.
- Large tips in the "no meniscus" state read like 20 nm tips: up to 59 % error held-out.
- AC160: 77 % median error on small tips.

**3. New data:** about 82 min of labelled twin calibration
- AC240 A0 4 nm: 10 samples × 10 radii (2-100 nm), covering roughness, modulus, correlation length and five
  surface families.
- A0 2 nm and AC160 A0 1 nm curves; a 32-line bistability run; a Hamaker / half-angle test.

**4. Three physics fixes (estimator B)**
- Bimodal pixel forces → use the 5 % pixel quantile, which recovers the meniscus level. Large-tip worst error
  59 % → 0.75 %.
- Small tips: the A0 4 nm curve is nearly flat, so rescan at A0 2 nm, where sensitivity doubles and
  sample-to-sample scatter halves. Held-out small-tip mean error 16.8 % → 8.9 %, worst 83 % → 45 %.
- Ambiguity band (reads like 17-30 nm) → A0 30 nm check, which is free of bistability.

**5. What did not help (kept as negative results)**
- Roughness correction: measured roughness depends on the tip itself, and held-out errors got worse.
- GP and tree residual models: some gain on the small-tip tail, wider intervals. Not chosen over the physical
  rescan.

**6. Blind test** (fresh seed, frozen model, live): 14 AC240 conditions: median error 1.0 %, worst 13 %, 13/14 within 10 %, all inside their intervals. A's table on the same scans: worst 23 %. On AC160 (4 conditions): worst 10 %.

**7. Same tip, different surfaces:** a 6 nm tip read 5.5-6.4 nm on 5 surfaces (A's table: 4.3-6.3 nm); a 40 nm tip read 39.9-40.2 nm.

**8. Honest limits**
- 2-5 nm tips: ±(10-45) % remains (sample offsets of about 0.1 nN).
- Intervals are empirical, not 95 %.
- AC160 large tips on rough samples are unresolved; AC55 is uncalibrated.
- Hamaker and half-angle had no effect in this twin, so a real instrument needs its own calibration.

**Run it:** `py -3.14 -m afmac.c5x`. Two or three short 100 nm scans, about 1 min. No tip or sample settings
are read or changed.

# E18 (partial slow rescan as a check on the fast reading; post hoc): choices fixed before the pilot (Part 1) and before the main run (Part 2)

## Part 1. Pilot rules, written 2026-12-16 02:58 EST (file time), before any window number

No E18 statistic has been computed on anything: no window reading, no D, no slow-only fraction of an inner row. `results/e18_rescan` does not exist.

### What had been seen before this part was written
- Everything in README sections 1-4, `results/e16_shells/tables.md` and both 15 Dec research notes (`Research_StopRule_Fixes_2026-12-15.md`, candidate A and section 3, never run; `Shell_Finding_and_New_Ideas_2026-12-15.md`).
- The per-seed signed errors of the 24 inner rows, states `bse_low` and `bse_low+bse_high` (printed from `results/e3*/calibration.csv` while writing this; the same numbers E12 used). The two inner wrong accepts of E12 are Q980_9h_AC_Overview_Nital and _Vilella read by the inner_Q980_0h_WC models: fast -5.26 and -5.36 pp, fused -5.09 and -4.02 pp.
- The integer shift between the fast and slow probability maps of the 24 inner rows (seed 0, `fuse.estimate_shift`), and the mean and standard deviation of the grey levels of the 12 fast and 12 slow images. No label was read for these.

### The rule (as given in the brief)
1. Fast BSE, three models (seeds 0, 1, 2). Range > 2.5 pp: full slow scan, E12 step 2.
2. Range <= 2.5 pp: rescan K windows slowly at fixed grid positions. d_w = mean over seeds of the slow fraction minus mean over seeds of the fast fraction, on the same scored pixels of window w; D = mean over windows. |D| <= 2.5 pp: accept the fast estimate. Otherwise full slow scan, then E12 step 2 (accept if the range of the three final fractions <= 2.5 pp, else abstain).
3. Reported, never submitted: corrected estimate = fast estimate + D, standard error = sd(d_w, ddof 1) / sqrt(K).
Cost = dwell x pixels. Window cost = slow dwell x every scanned pixel, margin included. A later full slow scan is charged on top.

### Fixed details (not choices)
- Positions: K = n^2 windows, centres at floor((i + 0.5) x 1024 / n + 0.5) for i = 0..n-1 in y and x (n = 2: 256, 768; n = 3: 171, 512, 853). Scored box: S x S around the centre. Scanned box: scored box plus the margin m on every side. All inside the 1024 crop.
- Registration: the slow windows are matched to the fast image by one integer shift per field (zero-mean normalised cross-correlation, both images smoothed with a Gaussian of sigma 1.5 px, correlation surfaces summed over the K scanned windows, search +-32 px). Peak below 0.3 or on the edge of the search: shift (0, 0), flagged. Slow pixel (y, x) is read against fast pixel (y + dy, x + dx). Images only, no map and no label.
- Fractions: share of scored pixels with p > 0.5, maps stored as float16 first (as the cache).
- Optimistic bound ("crop"): the slow reading is cut from the cached full slow map (the network saw the whole slow crop). CPU only.

### Candidates (12 configurations)
Layouts (K x S, scored size): 4x160, 4x192, 9x128, 4x256.
Readers of a slow window, using only the scanned slow pixels and the fast image of the field:
- **pool-32**: margin 32 px. Every scanned window is z-scored with the mean and standard deviation pooled over all K scanned slow windows (the network z-scores a whole 1024 crop in training; the pooled windows stand in for it), predicted on its own with the 8 transforms, centre S x S read.
- **paste-32**: margin 32 px. The scanned slow windows are mapped to the fast grey scale by one affine map per field (pooled mean and standard deviation of the slow windows matched to those of the fast pixels at the same registered positions), rounded to uint8, pasted into the fast image, and the composite is predicted as a whole image (whole-image z-score, 8 transforms). Scored pixels read.
- **paste-0**: as paste-32 with no margin (the fast image gives the context).
Scanned pixels: 4x160: 200,704 (m 32) / 102,400 (m 0); 4x192: 262,144 / 147,456; 9x128: 331,776 / 147,456; 4x256: 409,600 / 262,144.

### Choice of the configuration (no label used)
Fidelity = root mean square over the 24 inner rows of (D_real - Delta_full), where Delta_full is the mean over seeds of the full slow fraction minus the mean over seeds of the full fast fraction (cached maps), the quantity a full slow scan would show. **Choose the cheapest configuration (fewest scanned pixels) whose fidelity is at most 1.25 pp (half the margin). Equal cost: the smaller fidelity. If none passes: the one with the smallest fidelity, and the idea is reported as not meeting its own bar.** Also reported, not used: the same on the 15 rows that reach step 2, and the split into window sampling (crop - Delta_full) and reader (real - crop).

### Choice of the estimate after a full slow scan
On the 24 inner rows, error of the three-seed mean (starter `summarize()` weighting), fused (`fuse.fuse_views`, as E12) against slow-only (`bse_high` map alone). **Slow-only only if its error is lower by more than 0.2 pp; otherwise fused (E12's form).** E12 step 2 then uses the range of the chosen fractions.

### Pilot report (all 12 configurations shown; the choice is made only by the rules above)
Per configuration: rows reaching the rescan, flagged, bad rows (fast estimate more than 5 pp off) caught, false alarms (flagged, fast estimate within 5 pp), wrong accepts, coverage, error over all rows (forced answer), beam (x fast), full slow scans; next to E12, always slow, and the same number of full slow scans per calibration specimen given to random rows (all assignments, mean). Per row: fast range, fast error, Delta_full, D (crop and real), corrected estimate and its standard error, decision. Inner models only (`runs/inner_*`, `cache/probs/inner_*`); no outer map, no E15/E16/E17 model.

## Part 2. Final design for the main run, written 2026-12-16 04:39 EST, after the pilot and before any main number

The only change to Part 1 after window numbers existed was its time stamp (it said 03:05; the file time is 02:58). The crop part ran at 03:03, the GPU part 04:34-04:37 (after all nine E17 models existed and the queue had exited), the report at 04:37. Pilot: `results/e18_rescan/pilot.md`.

### The design, fixed by the Part 1 rules
- **Windows: 4 x 256 px scored, 32 px margin (4 x 320 px scanned, 409,600 px = 39 % of a slow scan; 13.0 fast-scan units on Nital fields, 7.8 on Vilella), centres (256, 256), (256, 768), (768, 256), (768, 768).**
- **Reader: paste-32** (slow windows grey-matched to the fast scan, pasted into it, the composite predicted as one image).
- **After a full slow scan: slow-only** (`bse_high` map alone). E12 step 2 uses the range of the three slow-only fractions.
- Margin 2.5 pp, tau 2.5 pp, registration and every other detail as in Part 1. Code: `scripts/e18_rescan.py`, constants `CHOSEN_CONFIG`, `CHOSEN_FINAL_MODE`.
- By its own rule the configuration **does not meet the fidelity bar**: RMS(D_real - Delta_full) is 2.72 pp over the 24 inner rows (bar 1.25), 0.78 pp over the 15 rows that reach the rescan. No configuration met the bar on 24 rows; the rule then takes the smallest, which is the most expensive one. On the 15 rows, 4x256/paste-0 (0.96) and 4x192/paste-32 (1.17) would have passed at 262,144 px; the 24-row criterion was the one written down and it stands.

### What the pilot showed (inner rows, starter-only inner models; all reported, nothing re-chosen)
- 7 bad rows; the range catches 5; 2 reach the rescan (Q980_9h_AC Overview Nital and Vilella, inner_Q980_0h_WC models). Vilella is caught (D +2.80, Delta_full +2.67, slow-only -2.69 pp after the slow scan). Nital is not (D +2.17); the slow scan of that field reads it at -4.46 pp too, so no slow-scan check can catch it with these models. 8 of 12 configurations catch the Vilella row, 4 do not: the catch is marginal.
- 1 false alarm: AsCast_Detail_Vilella (inner_Q980_9h_AC; fast -4.36, after the slow scan -3.16). One window is misread by +13 pp (+38 to +65 pp with smaller windows); the reader, not the sampling, is the weak part on some fields. Pooled z-scoring of windows on their own is unusable (fidelity 6-7 pp).
- Chosen design: 2 wrong accepts, 22/24 accepted, error 1.77 pp, beam 18.6 x fast, 11 full slow scans. E12 with the same final estimate: 3, 22/24, 1.93 pp, 10.4 x. E12 as published (fused): 2, 19/24, 2.67 pp, 10.4 x. Always slow (slow-only): 1, 24/24, 1.59 pp, 26 x. Same 11 slow scans on random rows: 4.1 wrong accepts on average, 2.78 pp, 12.5 x. With the fused final estimate the same windows give 1 wrong accept against E12's 2 (sensitivity, not chosen). Like for like the rescan removes one wrong accept for about 8 fast-scan units of extra beam per 24 rows.
- Slow-only adds one wrong accept that fused avoids by abstaining (AsCast_Overview_Nital by inner_Q980_0h_WC, slow-only -5.22 pp). Slow-only was chosen by error (1.59 against 2.41 pp), as the rule says.
- Corrected estimate fast + D, 15 rows reaching the rescan: mean |error| 1.28 pp against 2.00 pp for the fast estimate; both bad rows within 5 pp (-3.09, -2.55); only 8 of 15 within 2 SE of the label, so the standard error is too small to use as an interval.
- Fresh inference reproduces the cached inner maps exactly (`pilot_inference_check.csv`).

### What had been seen before Part 2 (why the main run is post hoc)
- **The whole-field fast and slow errors of all 12 main fields were known** for the starter-only and E16 models (README sections 2.1 and 2.4, `results/e3/heldout.csv`, `results/e16_shells/tables.md`), so whether a field's slow scan disagrees with its fast scan can be read off them: for example Q980_9h_AC_Overview_Nital, E16 models, fast -4.18 and slow -0.38 pp; starter-only Q980_9h_AC_Overview_Vilella fast -4.00, slow -1.43 pp. The main run is a description, not a test.
- No E18 statistic (window, D, flag) has been computed on any main field. E17 results: none seen by me (models finished 04:32; no evaluation run here).

### Main run (once, after review; `--stage main --confirm-main-run`)
- Fields: the 12 held-out fields, `bse_low` then `bse_high`, each fold read by its three outer models (seeds 0, 1, 2).
- Model sets, all reported: **starter-only (`runs/`)**, **E16 (`runs_e16/`)**, **E17 (`runs_e17/`)**. Fast and slow full maps and the windows are all predicted fresh by the same models; for the starter-only set the fresh fast fractions are compared with `results/e3/heldout.csv`. Reference fractions from `results/e3/heldout.csv`; no label file is opened.
- Metrics per set: wrong accepts, coverage (accepted / 12), error over all fields (forced answer, starter weighting), beam (x fast, windows and full slow scans charged), full slow scans, bad fast fields caught by the range and by the rescan, false alarms, near misses (accepted, 3-5 pp), per-field D, SE, corrected estimate and decision. Next to: E12 as published (fused), E12 with the slow-only final estimate, always slow (slow-only and fused), always fast, and the same number of full slow scans per specimen given to random fields (every assignment, mean and range).
- **Reading fixed in advance.** Per set, against E12 with the same (slow-only) final estimate: "helps" = fewer wrong accepts, or equal wrong accepts and fewer near misses, with beam below always slow; "no help" = the same decisions apart from extra beam; "harms" = more wrong accepts. The motivating case: on the E16 and E17 sets, Q980_9h_AC_Overview_Nital must be sent to the full slow scan; if it is not on E16, the idea fails on the case it was built for. Twelve fields, counts only, no significance claim.

### Status
Post hoc exploration and an extension (a partial view needs its own cost line; the starter's `Replay` only knows whole views). It changes no earlier result. The starter-only E12 stays the headline.

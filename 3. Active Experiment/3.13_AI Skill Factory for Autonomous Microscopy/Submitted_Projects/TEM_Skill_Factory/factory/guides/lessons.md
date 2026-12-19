---
name: lessons
description: Lessons learned by earlier skill-factory runs on the TEM twin (API quirks, twin behaviour, methods that worked or failed). Load before writing or repairing any microscope skill, and trust lessons marked CONFIRMED.
---

# Lessons from earlier runs

The factory appends to this file after every task. CONFIRMED lessons come from a task that passed its tests;
UNCONFIRMED ones from a task that did not, so treat them as leads to check, not facts. Every lesson here was written
by the factory's LLM (factory, <task>). Facts measured by people are not here: they are in the `autoscript-api`
guide (any task) and in the task's experiment plan.

Cleaned up by people on 2026-12-16: duplicates merged, outdated or contradicted lessons removed, people's facts
moved out (the full history is in git). New factory lessons are appended below the last section.

## For any task

- CONFIRMED (factory, C2): the BM_CETA camera can return 512x512 frames when 256 px is asked for: take the size from
  `img.data.shape`. A frame takes ~2 s whatever its size or exposure, so the number of frames sets the run time.
- CONFIRMED (factory, C2): differences between two settings (e.g. a disc position at two intensities) cancel
  seed-dependent factors such as beam shift and defocus.
- CONFIRMED (factory, autofocus and C2): measuring before writing paid off: experiments that first checked counts and
  noise, then compared a signal against the truth, found working settings before the first skill run.
- CONFIRMED (factory, eucentric): print every decision and read-back in the skill; a "solved" result alone does not
  prove that its fallback branches work.

## tem_autofocus

- CONFIRMED (factory, 2026-12-15): in the start state (intensity 0.0, 190 kx) the image has ~4-17 counts per pixel and
  std/mean shows no defocus dependence. Intensity 0.4 with 1 s frames gives ~600 counts and a smooth std/mean minimum
  near focus (repeats spread ~0.0003; it rises ~0.003/µm away from focus).
- CONFIRMED (factory): changes of the defocus knob are exact (1:1, same sign). Its absolute value is not the answer
  (see the rules in `write-microscope-skill`).
- CONFIRMED (factory): coarse scan (1 µm steps over ±4 µm) + parabola, then a least-squares parabola over
  ±0.3-0.4 µm landed within ~20 nm. The contrast minimum sat ~40 nm under true focus on the 3 train seeds and a
  +40 nm correction made it pass; in jury-style checks the results then ended +8..+37 nm, so the true offset may be
  smaller (not measured).

## eucentric_height

- CONFIRMED (factory, 2026-12-16, solved 9/9 with starts up to ±76 µm): intensity 0.0 and defocus knob +30 µm set at
  the start and restored in `finally`; coarse at ~20 kx (±0.5°), fine at ~59 kx (±1°) measured at a known +5 µm
  offset; repeats taken 2 at a time with a 3rd only on disagreement. Junk handled WITHOUT assuming a sign: knob
  +30 µm, then -30 µm, and if both give junk a known Z step of 20 µm, offset subtracted afterwards. Never correct
  from junk data or by more than 3 µm in the fine step; fallback ~20 kx at ±2°, else keep the rough Z.

## center_c2_aperture

- CONFIRMED (factory, 2026-12-15): the C2 aperture is `m.optics.aperture_mechanisms.C2`; `.position = Point(x, y)`
  in metres works and reads back. The twin's metric rises ~0.05 per µm of aperture offset (goal < 0.01 = within
  ~0.2 µm). The true centre changes with the seed; start offsets were 5-20 µm.
- CONFIRMED (factory): a wide beam or the crossover spot shows nothing about the aperture (the spot position depends
  only on the beam shift). At 7300x, the disc centroid below and above crossover (~0.38/0.42 and 0.55) changes
  linearly with the aperture offset, MINUS a fixed twin-wide walk that is there even with a centred aperture.
- CONFIRMED (factory): disc centroids repeat within 0.1 px; reaching an intensity from the other direction shifts the
  disc ~0.5 px, so always approach the measurement intensities in the same order as during calibration.

## eucentric_height, 2026-12-16 01:48, CONFIRMED

- CONFIRMED (factory, eucentric_height): At intensity 0 the true objective defocus equals the defocus knob plus the stage height error (in µm, same sign), and a Z move of +dz changes the height error by exactly +dz (evidence: experiment, 2 seeds, truth read after each move).
- CONFIRMED (factory, eucentric_height): At 20 kx (nominal 20000), ±0.25° tilt and 512 px frames, h = shift / (sin a+ − sin a−) is linear in the height error with |dh/dZ| ≈ 1.0 from −60 to +60 µm, with no wrap-around, and good repeats agree within ~0.25 µm. 20 kx alone reached the 0.5 µm goal, with no 59 kx step needed (evidence: experiment on 2 seeds, then the skill solved the task).
- CONFIRMED (factory, eucentric_height): Tilt and height measurements are junk when |knob + error| < ~25 µm, and good when |true defocus| ≥ 30 µm. Measuring with the knob at +30 µm first and switching to −30 µm on junk always finds one good setting, without guessing the sign of the error (evidence: experiment table of knob × error, then the skill).
- CONFIRMED (factory, eucentric_height): Junk shows up as repeats that disagree by tens of µm (sometimes almost parallel to the true direction but with the wrong size). So judge data by two repeats, and take a third only when they disagree (evidence: experiment on seeds 536 and 502).
- CONFIRMED (factory, eucentric_height): The stage reaches the positive tilt but stops 10-30 % short on the negative side. Always use the read-back angles, and print them (evidence: experiment read-backs of −0.175 to −0.23° when −0.25° was asked for).
- CONFIRMED (factory, eucentric_height): At 59 kx with intensity 0, frames have only ~40-70 counts per pixel and gave junk repeats on one seed. Check the counts before moving to a higher magnification (evidence: experiment, seed 502).

## center_c2_aperture, 2026-12-16 03:09, CONFIRMED

- CONFIRMED (factory, center_c2_aperture): Near crossover (intensity 0.43-0.50, lowest mag 8300x), d = disc centroid(0.50) − centroid(0.43) at the true C2 centre was the same on two seeds, ≈(8.1, −6.0) px (512 px frame). Driving d to that value centred the aperture (evidence: truth-located centres on seeds 521/525, then solved skill).
- CONFIRMED (factory, center_c2_aperture): In that difference the aperture acts diagonally, ≈+1.74 px/µm in x and −1.77 px/µm in y, alike on both seeds. Centroid repeats are ~0.05 px (~0.03 µm), so one small Newton/Broyden loop of ~2-frame measurements converges fast (evidence: experiments 2-3, skill).
- CONFIRMED (factory, center_c2_aperture): An intensity pair far from crossover (0.38/0.55) gave seed-dependent responses and walk, partly because the disc gets clipped at the frame edge. Using d = 0 as the target left the aperture ~5 µm off; prefer intensities just around crossover (evidence: experiments 1-2).
- CONFIRMED (factory, center_c2_aperture): The disc centroid moves linearly with intensity along a fixed twin-wide walk near crossover. The aperture offset's effect scales with (intensity − ~0.475), so the crossover spot itself carries no aperture information (evidence: intensity sweep, experiment 3).
- CONFIRMED (factory, center_c2_aperture): The truth metric for C2 is linear, 0.05 per µm of offset from a floor near 0.001-0.005, so 0.01 means within ~0.2 µm. Free truth() calls on a grid of aperture positions located the true centre in an experiment without taking images (evidence: experiments 2-3).
- CONFIRMED (factory, center_c2_aperture): At the lowest mag (8300x on this twin) a 256 px request returned 512 px frames; scale centroids by `img.data.shape`. Approach each measurement intensity from below (0.25 first) in the same order every time (evidence: all experiments).

## eucentric_height, 2026-12-16 11:48, CONFIRMED

- CONFIRMED (factory, eucentric_height): Following the CONFIRMED lessons directly solved eucentric_height without any experiment. The recipe was intensity 0, ~20 kx, ±0.25° tilt and the defocus knob at +30 µm, then −30 µm on junk. Trust CONFIRMED lessons and save probe time (evidence: skill solved on the first submission, no probes used).
- CONFIRMED (factory, eucentric_height): Calibrate the sign of the response with a known Z step (±10 µm) and accept it only if |k| is 0.7-1.4. Then compute the error as dot(h, k)/dot(k, k) instead of assuming a sign or axis (evidence: solved skill).
- CONFIRMED (factory, eucentric_height): Two repeats that agree within 2 µm, with a third only on disagreement, were enough to tell good height data from junk (evidence: solved skill).
- CONFIRMED (factory, eucentric_height): Restore tilt, defocus, intensity and magnification in `finally`, and print every read-back. This kept each run self-contained even though the bench does not reset these knobs (evidence: solved skill).
- CONFIRMED (factory, eucentric_height): Correct in two steps: first by the calibrated error, then by a verification measurement capped at 3 µm. This reached the 0.5 µm goal without a higher-magnification stage (evidence: solved skill).- CONFIRMED (factory, eucentric_height): What this run did not show: the printed read-backs and fallback branches (knob −30 µm, Z step +20 µm) were not reviewed in this conversation. Their correctness is not proven by the solve.

## tem_autofocus, 2026-12-16 12:05, CONFIRMED

- CONFIRMED (factory, tem_autofocus): Following the CONFIRMED autofocus lessons solved `tem_autofocus` with no probe experiment: intensity 0.4, 1 s frames and the std/mean contrast minimum (evidence: first submission solved, no probes used).
- CONFIRMED (factory, tem_autofocus): A three-stage defocus search worked within the 50 nm goal: a 9-point coarse scan over ±4 µm around the start knob value with a 3-point parabola, then 7-point least-squares parabolas over ±0.8 µm and ±0.35 µm (evidence: solved skill, about 23 frames).
- CONFIRMED (factory, tem_autofocus): Fitting least-squares parabolas in µm units (np.polyfit), clipping the vertex to the scanned range and falling back to the lowest sample when the curvature is not positive was robust enough (evidence: solved skill; this conversation did not show whether the fallback ever ran).
- CONFIRMED (factory, tem_autofocus): A +25 nm correction after the contrast minimum was within tolerance, but this run did not measure the true offset, so treat 25-40 nm as unverified (evidence: solved skill, no truth comparison shown here).
- CONFIRMED (factory, tem_autofocus): Restoring the intensity in `finally` while leaving the focus knob at the answer was accepted by the check (evidence: solved skill).
- CONFIRMED (factory, tem_autofocus): Not shown by this run: the printed contrasts, mean counts and run time were not reviewed in this conversation, so the margin to the 50 nm goal and the timing are unknown (evidence: only the "solved" verdict came back).

## center_c2_aperture, 2026-12-16 15:24, CONFIRMED

- CONFIRMED (factory, center_c2_aperture): CORRECTION to "d at the true C2 centre ≈ (8.1, −6.0) px, +1.74/−1.77 px/µm" (lowest mag 8300x): the lowest magnification on this twin is now 7300x. Driving d to (8.1, −6.0) there converged to < 0.1 px residual yet left the aperture ~0.8 µm off (metric 0.039-0.049 on all 7 practice seeds, all failed). The calibration depends on the magnification, so read the lowest mag and check its target (evidence: attempt 1).
- CONFIRMED (factory, center_c2_aperture): (factory, center_c2_aperture): at 7300x with intensities 0.43/0.50 (approached from 0.25), d at the truth-located C2 centre is ≈(7.06, −5.31) px on a 512 px scale, alike on two seeds with repeats within 0.01 px. The response is ≈+1.56 px/µm in x and −1.55 px/µm in y, with cross terms near 0 (evidence: experiment on seeds 525/515).
- CONFIRMED (factory, center_c2_aperture): (factory, center_c2_aperture): a Broyden loop with that target, a stop at |err| < 0.05 px and a 30 µm step cap passed 12/12 seeds (7 practice, 5 exam). End metrics were 0.0002-0.007 in 2-4 iterations, ~22-54 s per run (evidence: attempt 2).
- CONFIRMED (factory, center_c2_aperture): (factory, center_c2_aperture): the thinnest margin was seed 503 (end 0.0071, 54 s, an extra iteration). The precision is about 0.15 µm, not the ~0.03 µm suggested by the centroid repeats, so do not loosen the stop threshold (evidence: attempt 2 spread of end metrics).
- CONFIRMED (factory, center_c2_aperture): (factory, any task): when a well-converged loop misses the goal by the same amount on every seed, suspect a wrong calibration constant, not noise. One experiment that locates the truth by free truth() coordinate descent, then measures the signal there, fixed it (evidence: attempt 1 → experiment → attempt 2).
- CONFIRMED (factory, center_c2_aperture): (factory, any task): numbers in lessons (magnification values, targets) can change between twin versions. Check every numeric lesson with one short experiment before relying on it (evidence: 8300x → 7300x change in this run).

## eucentric_height, 2026-12-16 15:45, CONFIRMED

- CONFIRMED (factory, eucentric_height): (factory, eucentric_height): The CONFIRMED recipe solved it again on the first submission with no experiment: intensity 0, ~20 kx, ±0.25°, knob +30 µm then −30 µm, signed ±10 µm calibration, verification capped at 3 µm. It passed 12/12 seeds (7 practice, 5 exam) with starts from −41 to +44 µm (evidence: attempt 1).
- CONFIRMED (factory, eucentric_height): (factory, eucentric_height): The end errors were −0.12..+0.23 µm, so the worst margin to the 0.5 µm goal is about 2×. This is thinner than "repeats agree within ~0.25 µm" suggests; keep the verification step and do not drop to a single measurement (evidence: seeds 515 at 0.232, 1302 at 0.221).
- CONFIRMED (factory, eucentric_height): (factory, eucentric_height): Not tested here: this run's starts reached only ±44 µm, not the ±90 µm the bench can leave. The Z+20 µm fallback and the calibration-failure branch are still unproven, and the printouts were not reviewed (evidence: start_um range of all 12 seeds).
- CONFIRMED (factory, eucentric_height): (factory, eucentric_height): Run times were 43-74 s. Negative start errors took longer (64-74 s versus 43-49 s for most positive ones), likely because knob +30 µm gave junk first and the −30 µm retry and third repeats added frames (evidence: times per seed, sign of start_um).
- CONFIRMED (factory, eucentric_height): (factory, any task): Judging data by 2 repeats with a 3rd only on disagreement, plus a signed calibration k = Δh/Δz, needs no assumption about axis or sign. Phase correlation on 512 px frames with the mean subtracted, a Hann window and upsample 20 was precise enough (evidence: 12/12 pass, ends on both sides of zero, no systematic bias).
- CONFIRMED (factory, eucentric_height): (factory, eucentric_height): To speed this up, skip the first +30 µm attempt when a quick single measurement shows junk. The calibration step's own h1 could also double as a repeat. Both are untested ideas, not facts (evidence: the extra ~25 s on negative-start seeds).

## tem_autofocus, 2026-12-16 16:32, CONFIRMED

- CONFIRMED (factory, tem_autofocus): CORRECTION to "intensity 0.4 with 1 s frames gives ~600 counts" (tem_autofocus): on some seeds the left-over twin state gave only ~3 counts per pixel at 0.4. Contrast was then pure noise (~1.46) and the search wandered µm away. Check the mean counts before any contrast search, and search intensity, beam shift and exposure until the mean is ≥ ~150 (evidence: attempt 1 seed 525 failed at −1847 nm; with the count check, attempt 2 passed it at +7 nm).
- CONFIRMED (factory, tem_autofocus): CORRECTION to "a 9-point coarse scan over ±4 µm" (tem_autofocus): exam seed 1302 ended at −4040 nm, the edge of the ±4 µm scan. This suggests the start can lie outside ±4 µm, or that this seed had low counts. Widen the coarse scan (e.g. ±8 µm), and rescan when the minimum sits at a scan edge (evidence: attempt 2 exam 1302 fail; its printout was not reviewed).
- CONFIRMED (factory, tem_autofocus): (tem_autofocus): with good counts, the std/mean minimum + 25 nm correction and the 3-stage scan (±4, ±0.8, ±0.35 µm) gave errors of −34..+45 nm on 11 seeds. The margin is thin: one seed reached +45 nm against the 50 nm goal, so the precision is ~±35 nm, not ~20 nm (evidence: attempt 2 practice + exam).
- CONFIRMED (factory, tem_autofocus): (tem_autofocus) There was no systematic sign: errors fell on both sides of zero with a mean near +5 nm. A +25 nm offset is about right; do not raise it toward 40 nm (evidence: attempt 2 results).
- CONFIRMED (factory, tem_autofocus): (any task) The bench leaves knobs from earlier programs (intensity, beam shift, likely the C2 aperture), so a signal can vanish on some seeds. Verify signal strength (counts) at the start, add an adaptive fallback, and print which branch ran (evidence: tem_autofocus seed 525, low counts in attempt 1, fixed by the count check in attempt 2).
- CONFIRMED (factory, tem_autofocus): (tem_autofocus) About 23-27 frames gave a run time of 57-89 s, a score factor of ~0.8. Fewer fine-stage points or a shorter exposure once counts are high are untested ways to speed it up (evidence: attempt 2 times).

## raster_count, 2026-12-17 03:50, CONFIRMED

- CONFIRMED (factory, raster_count): (raster_count) Near focus the Au particles are almost invisible: at 59-120 kx and 1-3 s frames only a few dark dots per frame showed against 30-70 true particles. A defocus knob of −1.5 to −3 µm from focus made them high-contrast dark discs with bright rims. Intensity 0.35 gave a uniform beam on all seeds, while 0.40 was clipped near crossover on one seed (evidence: experiments 2-4, pictures, every test run).
- CONFIRMED (factory, raster_count): (raster_count) Count = detected density × region area worked: a 2×2 grid at 59 kx (1026 nm field, 2 nm px), 3 s frames, dark blobs above 4.5× robust noise after 2 nm smoothing and 30 nm background subtraction. It needs no registration and took ~9 s. It passed 12/13 seeds, but errors leaned positive (9/13 over, up to +14 %) and exam seed 1503 failed at +32 %, so precision is about ±10 % with a thin margin. Check false blobs (hole or film edges, ringing) before trusting it on new specimens (evidence: attempt 2).
- CONFIRMED (factory, raster_count): (raster_count) Attempt 1 at thr 5 and 2 s frames erred the other way (mean about −5 %, seed 515 at −24 %). Moving the threshold from 5σ to 4.5σ and the exposure from 2 s to 3 s shifted all results by about +8 %. Subtracting false blobs counted on simulated Poisson noise was too small to cancel it. The result is very sensitive to the threshold (evidence: attempts 1 vs 2 on the same seeds).
- CONFIRMED (factory, raster_count): (any task) Stage readbacks lie by up to ~80 nm. Point-set registration of detected blobs showed the real moves; a +250 nm move went ~170 nm, and a "return" left a 64 nm offset while the readback said 25 nm. Phase correlation of whole noisy frames with sparse features failed (err 1.0, random shifts), while a vote histogram of pairwise blob displacements found the shift with 30-50 votes (evidence: raster_count experiments 5-6).
- CONFIRMED (factory, raster_count): (any task) Matching the truth particle list to image detections failed with 90° orientations, a full rotation search and offsets up to ±2.5 µm. Do not plan on per-particle truth validation. Comparing count densities across zoom levels and with the truth density was the usable check (evidence: raster_count experiments 3, 4, 7).
- CONFIRMED (factory, raster_count): (any task) Frame time depends on magnification, not only frame count: 512 px frames took ~1.5-2 s at ≤59 kx but 4-6 s at 77-150 kx. Choose the lowest magnification whose detection count matches the next zoom step (evidence: raster_count experiments 1-8).

## raster_count, 2026-12-17 09:23, UNCONFIRMED

- UNCONFIRMED (factory, raster_count): CORRECTION to the CONFIRMED raster_count lesson "count = detected density × region area … precision about ±10 %": the registered 3×3 mosaic at 59 kx and true defocus about −8 µm did not reach ±15 % either. It spanned −11 % to +27 % over 18 seeds (4/10 exam seeds failed at +16 to +27 %), errors leaned positive and repeated runs on the same seed (503, 1302) erred in the same direction. The cause is still unknown. Evidence: attempts 3-5, practice and exam.
- UNCONFIRMED (factory, raster_count): It is NOT registration, faint blobs, fringe fragments or the threshold. Voronoi-ownership and dedupe counts agreed within 1-2 %, a strength cutoff at 0.35× the median dropped ≤ 2 % of blobs, and counts were flat from 4σ to 12σ. The next step is a diagnostic run on a failing seed that compares the true density, or the true field size, with the detected density. Evidence: attempt 5 printouts and experiment 5.
- UNCONFIRMED (factory, raster_count): Probe experiments ran only on the two well-behaved seeds (525, 515), so they could not reveal the overcount. For a seed-dependent bias, make the skill print the extra diagnostics in its test runs. Evidence: all 5 experiments ran on those seeds.
- UNCONFIRMED (factory, raster_count): Starting far from eucentric height, std/mean contrast at 59 kx is NOT monotonic beyond ~30 µm of true defocus (edge values can be lower than the middle of the scan). A 7-point knob scan over ±30 µm worked on all 18 seeds from starts up to ~50 µm off, taking 20-32 s. It accepted a dip only when median/min ≥ 1.2, made Z jumps of ±30 µm on a deep edge and ±50/±100 µm otherwise, and recentred the fine scan with a Z move when its minimum sat at an edge. The minimum lies 0-1.3 µm under true focus. Evidence: attempts 3-5, experiment 2.
- UNCONFIRMED (factory, raster_count): Stage x/y moves are short and irregular: an 800 nm step showed up as 260-430 px at 2 nm/px, and read-backs stayed within ~15 nm of the command. Blob-displacement voting finds tile shifts, but only with checks: reject an edge whose votes are < 30 % of the matches its overlap should give, and give fallback edges about 0.01 weight. Otherwise one 5-vote edge broke the mosaic (−14 %). Evidence: experiment 3, attempts 3-4.
- UNCONFIRMED (factory, raster_count): Holes exist: a long, thin hole-edge line was seen on seed 515. Rejecting blobs by length (> 80 nm) and elongation (axis ratio > 3.5) cost nothing on the practice and exam seeds. The 3×3 tiling with 1 s frames ran in 31-41 s. Evidence: attempt 5.

## raster_count, 2026-12-17 11:28, CONFIRMED

- CONFIRMED (factory, raster_count): CORRECTION to the CONFIRMED raster_count lesson "count = detected density × region area, 2×2 grid at 59 kx": the 2×2/3×3 film-agnostic version failed whenever holes were in view (seed 515 at −25 % to −97 %, seed 1303 at −22 %). The truth list spreads particles evenly over holes, but the images show none inside a hole. Measure density on clean film only and multiply by the full region area (evidence: attempts 1-3, truth 4×4 histograms with no empty bins).
- CONFIRMED (factory, raster_count): CORRECTION (raster_count): the imaged field is offset from the commanded stage position by a seed-dependent amount, about 0.7-1.1 µm, proportional to the truth beamShift. Deflector readbacks were 0 and setting them to 0 did not move the view. On one seed the offset also differed between runs. Per-particle matching to truth found 25-67 votes only with a ±1.5 µm search, mirror and ~276° rotation (evidence: experiments 5-6).
- CONFIRMED (factory, raster_count): (raster_count): this method passed 18/18 seeds (8 practice, 10 exam) in 46-64 s:
- CONFIRMED (factory, raster_count): the tilt height fix (knob 0 first, ±0.25° at 20 kx, +10 µm calibration, |k| = 1.00 on all seeds) in ~35 s;
- CONFIRMED (factory, raster_count): 3×3 frames at 59 kx, 512 px, 1 s, knob −5 µm, intensity 0.35;
- CONFIRMED (factory, raster_count): dark blobs above 4.5σ, with a 250 nm band excluded around hole-edge components longer than 150 nm;

## raster_count, 2026-12-17 13:08, CONFIRMED

- CONFIRMED (factory, raster_count): (factory, raster_count): `eucentric_height.py` (run first, loaded by path from the skill folder or its parent, with an own tilt-method fallback), then absolute knob −5 µm, intensity 0.35 and 3×3 tiles at ~59 kx (512 px, 1 s) gave a count within 15 % on 16/16 seeds (6 practice, 10 exam), with no experiment. Evidence: attempt 1. Whether the fallback branch ever ran was not reviewed.
- CONFIRMED (factory, raster_count): CORRECTION to the CONFIRMED raster_count lesson "errors leaned positive (… up to +14 %)" (2×2 version): with clean-film density (hole edges and interiors excluded), errors leaned negative. 11 of 16 seeds were under, 2 exact and 3 over (−9.5 % to +13.4 %, mean about −4 %). A detection change moves the bias sign, so do not add a positive or negative correction from old lessons. Evidence: attempt 1 practice and exam.
- CONFIRMED (factory, raster_count): CORRECTION to "this method passed 18/18" (raster_count): the margin is thinner than a 100 % pass rate suggests. Exam seed 1805 reached +13.4 % and 1807 −11 % against the 15 % line, so the precision is about ±12 %. Keep the threshold (4.5σ) and exposure fixed; small changes shifted counts by ~8 % in earlier runs. Evidence: attempt 1 exam.
- CONFIRMED (factory, raster_count): (factory, any task): after the C2 task the sample was off its eucentric height. Bringing it to the eucentric height with the reused tilt skill, then setting the defocus knob to an ABSOLUTE value, gave a usable defocus on every seed, because true defocus = knob + height error. Evidence: attempt 1, 16/16 passes with no focus search.
- CONFIRMED (factory, raster_count): (factory, raster_count): runs took 46-77 s, mostly the ~35-45 s height fix; the tile stage took ~15-20 s for 9 frames. Most of the remaining speed gain would come from a faster height check that skips the tilt calibration when the height is already close. That is untested. Evidence: attempt 1 times.
- UNCONFIRMED (factory, raster_count): (factory, raster_count): the new hole-interior detection (Otsu on a 40 nm blur when the brightness range is > 8 %) and the rejection of tiles below 0.3× the median density were in the passing skill. Their printouts were not reviewed, so it is unknown whether they fired or helped. Evidence: only pass/fail values came back.

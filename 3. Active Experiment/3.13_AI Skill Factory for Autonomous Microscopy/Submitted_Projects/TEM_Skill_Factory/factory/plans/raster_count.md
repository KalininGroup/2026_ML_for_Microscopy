## The task in plain words

Return `{"count": n}`: the number of particles in the region `region_nm` = [x0, y0, x1, y1] (stage coordinates in
nanometres, about 2 x 2 µm). The sample is gold particles on a holey carbon film. The count passes if it is within
15 % of the true number. The region is larger than one image at a useful magnification, so it has to be covered
with several images. The jury also uses specimens the factory has not seen.

- The count must come from the images. An experiment may read the true particles; the skill may not contain
  counts, densities or positions taken from them (a fixed density "passes" on one sample and fails on any other).

## Starting point

In the factory's tests the solved skills of the earlier steps have already run before this task: the C2 aperture is
centred, the sample is at the eucentric height and the image is in focus. The jury's bench does NOT guarantee that:
it may start this task with the sample off its eucentric height (so out of focus). Check the height and focus first
and fix them if they are off (the CONFIRMED lessons of eucentric_height and tem_autofocus describe working methods);
keep this check short when nothing is wrong (time counts in the score). Bring the sample to the eucentric height
(do not just compensate a large height error with the focus knob): see experiment 7.

You may REUSE the solved skills for this: `eucentric_height.py` (passed 100/100 in a 100-seed jury check) and
`tem_autofocus.py` (93/100) are delivered in the same folder as this skill. Load them by file path, for example
with `importlib.util.spec_from_file_location`, looking in `Path(__file__).parent` and, if not found there,
`Path(__file__).parent.parent` (in the factory's tests your file runs from a sub-folder). Call their
`run(microscope)` (no other arguments needed) before counting. Keep a fallback (your own short height and focus fix) in case a file is
missing or raises an error. They take about 40 s and 60 s: check in an experiment whether both are needed (for
example, focus only when the height is already close) and what the count looks like after them.

## Use your eyes, then put what you saw into code

You see some of the pictures each experiment and test took. Use them to decide (are the dots particles or noise? is
a blob a hole edge? are the particles only a few pixels wide?), and then turn each such decision into a CHECK IN THE
SKILL'S CODE (with the numbers that separate the cases in your pictures): the skill runs without any LLM, so it must
make these decisions on its own.

## A method that works in practice (from people who stitch TEM images)

1. Raster the stage over the region with about 20 % overlap between neighbouring tiles (a little margin around the
   region helps with particles on its edge).
2. Correct small stage errors with phase cross-correlation of the overlaps
   (`skimage.registration.phase_cross_correlation`). If there are no features in an overlap, the correlation can
   report a much too large shift: cap it (a shift far from the commanded move means the correlation failed) and then
   trust the stage position instead. The holes in the carbon film usually give good features.
3. For counting, a stitched picture is not required: find the particles in each tile, convert each one to stage
   coordinates (tile position + pixel offset through a calibrated pixel -> stage matrix), merge duplicates (two
   detections from overlapping tiles closer than about one particle radius are one particle), and count those whose
   centre lies inside the region.
4. Detection in each tile: subtract a smooth background (a strong blur of the image), threshold the difference from
   it using the measured noise of that image (for example a few times the robust noise, not a fixed number), remove
   tiny specks and anything that follows a hole edge, and fill holes inside blobs (limit the hole size, for example
   `skimage.morphology.remove_small_holes(area_threshold=...)`).

This is a suggestion, not a rule: change it if your experiments show something better.

## Experiments worth doing before writing the skill (you may read the true particles in an experiment)

0. **The start state.** Read the true height error and defocus at the start of your experiments (truth()). If they
   are far off, find a quick, reliable way to bring the sample to the eucentric height and into focus first (the
   CONFIRMED lessons of eucentric_height and tem_autofocus describe working methods), and check how a wrong height
   or focus changes your count. A defocus setting that works "from focus" means nothing if the start is not in
   focus.
6. **Is the count stable?** Count the same region several times with the TRUE defocus a little different (for
   example -1.5, -2, -3, -4 µm) and the threshold a little different, and starting from different leftover states
   (focus knob and height far off). A good skill gives about the same count each time; if the count moves a lot
   with a setting, the skill must control that setting itself (measure it), not assume it.

1. **Image vs. stage directions.** Move the stage by a known step in x, then in y, and measure the image shift. The
   image may be rotated and/or mirrored relative to the stage: build the 2x2 pixel -> stage matrix from this and
   check the pixel size against the image metadata.
2. **Stage accuracy.** Repeat the same move a few times (and go back to the start): how much does the real shift
   scatter? That tells you how big a correlation correction may be before you cap it.
3. **Correlation in the overlap.** With your planned overlap, does phase cross-correlation find the right shift?
   What do its shift and error value look like when the overlap has no features (for example over a hole)?
4. **What a particle looks like, and is it above the noise?** Compare one image with the true particles nearby: their
   size in pixels, how they look (contrast, rims), whether some touch or overlap, and how many true particles your
   detection finds and misses. For each setting (exposure, intensity, zoom, defocus), compare the particle contrast
   with the noise per pixel; if they are about equal, try more dose (longer exposure, more intensity, averaging
   pictures of the same spot) and check that the noise drops as expected. Print the sizes of the detected blobs too:
   blobs from noise and blobs from particles differ in size. Choose the magnification by ZOOMING IN STEP BY STEP on
   the same spot: if the next higher zoom finds clearly MORE particles, the small ones were not resolved yet, so keep
   zooming in; when two zoom steps give about the same count, use the lower of the two (fewer tiles means a faster
   skill). Two signs that the zoom is wrong: if most blobs are only 1-2 pixels wide, they are not resolved (zoom in);
   if a blob is much bigger than any particle, check whether it is a hole or film edge before you count it.
7. **Why does the count go wrong on some seeds?** (an open question from the previous run, run 2, 2026-12-17; a
   hypothesis to test, not a fact). That run's skill counted 16-27 % too many on 4 of 10 exam seeds. It never brought
   the sample to the eucentric height: it compensated start height errors of tens of µm with the focus knob (up to
   ±26 µm) and blind Z jumps of ±30/±50 µm, then counted at about −8 µm true defocus. In its exam, the seeds that
   failed (1604-1607) were all seeds that needed such a Z jump. Its experiments ran only on two seeds that counted
   well. Test this on a seed that FAILED (the factory now runs experiments after an attempt on a failing seed):
   per tile, compare the detected count with the true count in that tile's field. Then repeat with the sample at the
   eucentric height (tilt method) and the true defocus at −2 µm, and again at −4 and −8 µm. If the count is right
   only near the eucentric height or at a small defocus, the skill must get there first.
8. **Is the camera looking where the stage says? (alignment check)** On a real microscope, misalignments of the
   beam or the optics (beam shift, beam tilt / rotation centre, gun shift) can move the field of view away from the
   stage position, and the readbacks may not show it. In an experiment, compare the picture with the true particles
   to find the offset between the view and the stage position, on several seeds. Then test, as a microscopist
   would, whether the offset can be seen or measured by the skill without the truth:
   - focus wobble: change the focus back and forth: does the picture slide sideways? (a tilted beam does that; the
     slide per µm of focus shows the tilt)
   - intensity or spot size: does the view move when the beam is spread or squeezed?
   - magnification: does the view jump when the magnification changes?
   - the alignment controls (beam shift, image shift, beam tilt): does setting them move the view?
   Do these tests on a spot with clear features (particles, a hole edge) at a defocus where they show well, not on
   plain film or noise, and measure each picture move with phase cross-correlation (check first that two pictures
   without any change give ~0 shift).
   If one of these reveals the offset, the skill must measure and correct it before it counts (the region is given
   in stage coordinates). If none does, say so clearly in a FACT line.
5. **Holes.** Find a hole edge and check that your detection does not count the edge, the fringes along it or the
   inside of the hole as particles.

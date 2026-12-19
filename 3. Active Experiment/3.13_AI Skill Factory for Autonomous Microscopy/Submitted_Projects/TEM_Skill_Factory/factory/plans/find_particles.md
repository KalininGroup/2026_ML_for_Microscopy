## The task in plain words

Return `{"positions_nm": [[x, y], ...]}`: the STAGE positions (nanometres) of all particles within 3 µm of the start
position (a 6 x 6 µm square around it) that match BOTH `size_nm` [min, max] and `aspect` [min, max]. A position
counts if it lies within about half a particle diameter (+5 nm) of a true wanted centre, so the pixel -> stage
conversion must be accurate. The sample is a powder mix (MgO, Au, ZnO); the jury also uses specimens the factory has
not seen.

- Pass = F1 >= 0.6. F1 combines precision (how many returned positions are real wanted particles) and recall (how
  many wanted particles were found). Both must be decent.
- The square holds particles of ALL sizes and shapes; only a fraction is wanted (between ~3 % and ~36 % depending on
  the query). Returning every blob fails every query, so particles must be sorted by size and shape. Rough sorting is
  enough: no precise measurement is needed for F1 >= 0.6.
- Size = the VOLUME-equivalent diameter, (6 * V / pi) ** (1/3). For a round particle it is about its projected
  diameter. For a needle (length L, width d) it is about (1.5 * d**2 * L) ** (1/3), much smaller than L
  (L = 200 nm, d = 10 nm -> about 31 nm). Using the length instead would throw most wanted needles away.
- Aspect = length / width (about 1 for round particles, 3-50 for needles).
- The answer must come from the images. An experiment may read the true particles; the skill may not contain
  positions, counts or densities taken from them.

## Fact seen by people on the twin

- Particles look dark, each with a thin bright ring (a Fresnel fringe), on a brighter background. The opposite
  (bright core, dark ring) may also occur.

## Measured by an earlier run of this factory (UNCONFIRMED: only seeds 525 and 515; may depend on the seed and the spot)

- In focus the particles did not show, at any zoom from 36 kx to 190 kx (only a few big dark dots).
- With a few µm of defocus they did show: strong blobs at -2 µm (94 kx) and -3 µm (46 kx), with intensity 0.3 and
  1 s exposure (about 3000 counts per pixel at 46 kx, about 730 at 94 kx). At 0.5 s and intensity 0.2 the pictures
  were much noisier.
Check this on your own seeds before you build on it.

## Starting point

In the factory's tests the solved skills of the earlier steps have already run before this task: the C2 aperture is
centred, the sample is at the eucentric height and the image is in focus. The jury's bench does NOT guarantee that: it
may start this task with the sample off its eucentric height (so out of focus). See step 0 below.

## Use your eyes, then put what you saw into code

You see some of the pictures each experiment and test took. Use them to decide (is it sharp? are the dots particles
or film texture? is a blob a hole edge? are the particles only a few pixels wide?), and then turn each such decision
into a CHECK IN THE SKILL'S CODE (with the numbers that separate the cases in your pictures): the skill runs without
any LLM, so it must make these decisions on its own.

## A suggested method (from people; change it if your experiments show something better)

0. Check the height and focus first, and fix them if they are off (the jury may start with a height error): being at
   the eucentric height makes the focus setting meaningful, keeps the view in place when you zoom, and only then does
   a chosen defocus mean the same thing on every run. The CONFIRMED lessons of eucentric_height and tem_autofocus
   describe working methods. Keep this check short when nothing is wrong (time counts in the score).

Detection in one image:
1. Choose the magnification by ZOOMING IN STEP BY STEP. Start at a zoom where the smallest wanted size (`size_nm`
   min) is at least ~6-8 pixels wide (needles are thin: their width can be only a few nm). Then, on the same spot,
   go to the next higher zoom and detect again. If the higher zoom finds clearly MORE particles, or clearly different
   sizes, the particles were not resolved yet: keep zooming in. When two zoom steps give about the same particles and
   sizes, use that zoom. Two signs that the zoom is wrong: if most blobs are only 1-2 pixels wide, they are not
   resolved (zoom in); if a blob is much bigger than the largest wanted size, check whether it is a hole or film edge
   before you count it. (Do not use "sizes outside size_nm" as a zoom signal by itself: the powder always contains
   particles of all sizes, so a blob outside the range can be a real particle that is simply not wanted.) A higher
   zoom means more tiles, so do not go higher than needed.
2. Subtract a smooth background (a strong blur of the image), so uneven illumination, film thickness and bright
   holes do not spoil the threshold.
3. Threshold the DIFFERENCE from the background in both directions (darker OR brighter than grey), with the threshold
   set from the measured noise of each image (for example a few times the robust noise), not a fixed number.
4. Clean the binary image: remove tiny specks and anything that follows a hole edge of the support film (see
   experiment 4), then fill holes inside blobs (a dark core inside a bright ring must
   become one solid blob). Control the size of the holes you fill (for example
   `skimage.morphology.remove_small_holes(area_threshold=...)`; `scipy.ndimage.binary_fill_holes` fills every hole).
5. Label the blobs (`scipy.ndimage.label` or `skimage.measure.label`) and measure each one (`regionprops`: length,
   width, centre). Touching particles can merge into one long blob that looks like a needle: consider splitting blobs
   (for example a watershed on the distance map).
6. Sort: aspect = length / width; size = diameter for round blobs, (1.5 * width**2 * length) ** (1/3) for needles.
   Keep only blobs inside both wanted ranges. A blob outside the ranges is usually just a different particle: skip
   it. If the bright ring makes blobs look bigger than the true particles, correct for it.

Covering the 6 x 6 µm square (tiling):
7. Raster the stage over the square with about 20 % overlap between neighbouring images, plus a small margin.
8. Convert each kept particle from pixels to stage coordinates with the link measured in experiment 1 (any angle,
   mirror, the scale the picture really moves by, the offset) plus the position of that tile.
9. Correct stage errors with phase cross-correlation of the overlaps, but CAP the correction: a shift far from the
   commanded move means the correlation failed (for example no features in the overlap); then trust the stage.
   If the stage lands accurately enough for the required precision (see experiment 1), this step can be skipped.
10. Merge duplicates from the overlaps (positions closer than about one particle radius), and keep only centres
   inside the square.

## Experiments worth doing before writing the skill (you may read the true particles in an experiment)

Do them in this order. Each step needs the one before: you cannot judge a detector against the true positions
before you know where a true position lands in the picture (a "not found" could just mean "looked in the wrong
place"). Use your first experiments to settle steps 1 and 2; one experiment may cover several points. Measure the
noise first (two pictures of the same spot), and check the picture is not mostly noise before trusting it.

1. **Picture -> stage link, followed on something large.** Do not assume the picture is lined up with the stage,
   nor that it is turned by a multiple of 90°: fit ANY angle, a possible mirror, and the scale. Follow something
   large and clear: a hole edge (find one at lower zoom or by moving the stage), or the texture of the whole picture
   with an exposure long enough that two pictures of the same spot really look alike. Move the stage by known steps
   in x and in y (several sizes, both directions) and measure how far the PICTURE really moves. Compare that with
   the stage read-back and with the metadata pixel size: they may disagree. Also find the offset: where does the
   start position land in the picture? Repeat a move and come back: how much do the landings scatter? Take two
   pictures some tens of seconds apart without moving: does the picture drift?
2. **Check the link against the truth, with a tolerance.** Place the true particles on a picture with your link and
   look in a small window around each (a few pixels, not one pixel), or fit the angle and offset so the strongest
   blobs fall on the biggest true particles. When the link is right, the big true particles sit on clear blobs.
3. **Detection in one picture, at several settings.** With the link known, measure recall and precision against
   the true particles in view (all of them, and the wanted ones). Change one thing at a time: exposure, intensity,
   zoom (including well above 59 kx), and defocus from small to strong (a few hundred nm up to tens of µm, both
   signs). Print a table. Look at what a true particle looks like at its position (dark, bright, ring, size in
   pixels). For each setting, compare the particle contrast with the noise per pixel. If they are about equal, try
   more dose (longer exposure, more intensity, averaging pictures of the same spot) and check that the noise drops as
   expected. Print the sizes of the detected blobs too: blobs from noise and blobs from particles differ in size and
   shape. Pick the lowest zoom and the settings that give good recall. If nothing works, say so and try another
   detection idea (another threshold, a filter matched to the particle size, the ring).
4. **Holes.** The support film has holes. Find a hole edge and check what your detector does along it and inside
   the hole: edges and the fringes along them must not be reported as particles (they can look like long thin
   needles). Check how the background subtraction behaves across the edge.
5. **Tiling.** With the planned overlap, do neighbouring tiles line up using the link from step 1? If not, how big is
   the error, and does the overlap correlation fix it (cap the correction)?
6. **Is the camera looking where the stage says? (alignment check)** On a real microscope, misalignments of the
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
   If one of these reveals the offset, the skill must measure and correct it before it relies on positions. If none
   does, say so clearly in a FACT line.

Do not write the tiling skill until one picture finds most of the true particles in its view at the right
positions (as a guide: recall >= 70 % for the wanted ones). If you run out of experiments before that, say so in
your answer, and make the skill print what it measured (link, blob counts) so the test results can show what is
wrong.

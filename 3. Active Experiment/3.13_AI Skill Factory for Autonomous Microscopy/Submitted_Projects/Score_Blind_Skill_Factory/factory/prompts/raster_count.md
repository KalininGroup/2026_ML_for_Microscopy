# raster_count
Holey carbon film with Au particles. Image the given region `region_nm` = [x0, y0, x1, y1] (about 2 × 2 µm), stitch it, and return the number of particles as `{"count": n}`. Passes within 15% error.
Hints:
- If one image at a magnification that covers the whole region still shows the small particles, that is fastest. If not, use tiles.
- The stage does not move exactly as commanded. Stitch tiles by registering the images against each other, and avoid counting the overlaps twice.
- `region_nm` is given in the frame the skill can see (stage readback + position in the image), and grading uses this frame too. Moving the stage adds calibration errors to the readback, so determine positions by registering images against each other.
- Use ground truth to find out how much a misplaced region edge affects the count.
- Some particles are about 10 nm or smaller. Measure separately, against ground truth, how many small particles are missed and how many touching particles are undercounted. Do not paper over the missed fraction with a correction factor fitted to ground truth.
- It may start out of focus.

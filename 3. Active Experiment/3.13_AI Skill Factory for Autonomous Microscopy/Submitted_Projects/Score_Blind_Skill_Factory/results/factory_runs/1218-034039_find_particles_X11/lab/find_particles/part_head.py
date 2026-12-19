"""find_particles: list the particles of a wanted size and aspect ratio within +-3 um of the start position.

Physics
- MgO cubes, Au spheres and ZnO rods of a powder are weak objects in bright-field TEM.  At focus a small MgO cube changes
  the image by well below 1 % (it absorbs little and its phase shift gives no intensity change at focus), so with the
  shot noise of the camera most of them are invisible.  Their contrast is mainly PHASE contrast: out of focus the edge
  phase gradient turns into intensity (Fresnel contrast), which grows linearly with the defocus away from the
  lowest-contrast (Gaussian-focus) setting.  Going about 3-4 um to the underfocus side makes every particle a dark,
  sharp-edged object.  Delocalisation at this defocus is sqrt(lambda * df) = a few nm, below one pixel (about 3 nm).
  The beam is spread (condenser intensity up) until the whole field is lit; the original intensity is restored.
- Defocus is found from the images themselves: the contrast energy of a particle field is a parabola in defocus with its
  vertex at the lowest-contrast setting f0.  Five short images around the start give the vertex; the final setting is f0
  minus U.  The defocus readback is only used for RELATIVE changes and the original value is restored at the end.
- FEW TILES INSTEAD OF MANY: the 6 x 6 um search box needs about 16 tiles at the start magnification (3 um field), and
  the stage does not land where it is told (0.2-1.5 um on a 2 um move), so a big mosaic is slow and its registrations
  can lock to a wrong anchor.  The magnification is therefore lowered until the field is about 0.9 of the box (the
  largest available magnification whose field, scaled from the reported pixel size, is >= 5.4 um; 11 kx for 20 kx
  start), with a 2048 px camera frame so that the pixel stays about 2.7 nm.  Four such tiles (2 x 2, each shifted by
  about +-1.5 um, 50-75 % overlap with the first one) cover the box, so registration has a lot of common content even
  if the stage lands 1 um off.  The beam must be spread further for the larger field: the intensity is stepped up until
  the field is flat again.
- Frame.  The result is graded in the frame "stage readout + position in the image at the START magnification".  The
  start tile (start magnification, taken before any stage move) is the anchor.  A magnification change shifts and may
  rotate the image, so the low-magnification view is tied to the anchor by registration: stage moves of about 0.3 field
  (registered by FFT cross-correlation) give the 2x2 matrix G between stage displacement and image shift at each
  magnification (rotation, mirroring, per-axis gain, skew).  The orthogonal part (rotation from the direction of the
  stage x axis, mirroring from det G) of the two matrices gives the image-to-image map, the anchor tile is resampled
  into the low-magnification geometry with the reported pixel sizes, and template matching gives where the anchor
  centre lies in the low-magnification image.  This fixes the pose of the first low-magnification tile; the other tiles
  are registered against it (and each other) over the full shift range: phase-correlation candidates, scored by the
  normalised cross-correlation of the overlapping parts, consensus of the references, refinement.  If the link or a
  registration cannot be established the result says so (frame_link_ok, registration_failures, covered_fraction).
- Detection per tile: flat-field normalisation, 1 px Gaussian smoothing, threshold at k sigma of the measured noise
  (median absolute deviation of the image itself), morphological closing and hole filling, connected components.
  Area -> equal-area diameter, second moments -> aspect ratio.  Size = equivalent diameter: for round objects the circle
  of equal projected area (a 4 % correction between cubes and spheres and a 15 % wider window); for elongated objects
  (aspect >= 2.2) the diameter of the volume of a cylinder (width w, length L: (1.5 w^2 L)^(1/3)).  Objects cut by the
  dark edge of the illuminated field or the tile border are dropped; hollow rim arcs are rejected by solidity.  An
  object seen in several tiles is kept only in the tile where it is farthest from the border.
- What is ignored and why: specimen drift (a few 0.01 nm/s on the twin and a real column after settling, negligible
  against 3 nm pixels over ~60 s); beam-induced damage (dose of a few 10 e/A^2 per tile, one exposure per position);
  the spherical aberration (at a 3 um defocus Cs changes the contrast transfer of 10-60 nm objects by a few %, which
  changes contrast, not position); lens hysteresis of the defocus step and the focus walk of the condenser change (a few
  nm to a few 100 nm against an underfocus of 3-4 um: it changes contrast, not position); the image rotation change with
  magnification is measured, not ignored.
- The state that was changed (magnification, intensity, defocus, stage x/y) is restored; beam tilt/shift and apertures
  are never touched.
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, morphology
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a given size range and aspect ratio within 3 um of the start position: flood "
                        "the field, set an underfocus for phase contrast, lower the magnification so that 2 x 2 tiles "
                        "cover the box, tie the frame to the start-magnification tile by measured stage matrices and "
                        "template matching, register the tiles, and detect by threshold-and-fill blob detection.",
         "parameters": {"size_nm": "[min, max] equivalent diameter in nm", "aspect": "[min, max] length / width"}}

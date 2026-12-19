B = '<repo>/results/factory_runs/1218-025155_find_particles_X6/'
P = B + 'loop3/find_particles/try3/skill.py'
s = open(P).read()
i = s.index('"""')
j = s.index('"""', i + 3) + 3
DOC = '''"""find_particles: find powder particles of a wanted size / aspect ratio within +-3 um of the start view.

Physics
- Bright-field TEM of a powder on a thin film: particles are thicker than the film (and some are at a Bragg condition)
  and appear DARK. At the start the beam is a focused disc (crossover) that does not light the camera: the condenser
  intensity is stepped away from it until the whole frame is evenly lit (8x8-block statistics, not the global minimum,
  so that a dark particle is not mistaken for a beam edge). The intensity is restored at the end.
- What limits the detection of a weak crystal is the shot noise per nm2, i.e. the number of counts per nm2. The camera
  clips every NATIVE pixel (measured in the run: a binned frame is the sum of clipped native pixels, so binning does not
  lift the clip). A frame can therefore hold at most (clip level) / (native pixel area) counts per nm2: about 8 x 10^3 per
  nm2 in a wide-field frame whose native pixel is 2 nm and about 6 x 10^4 per nm2 at the start magnification (20 kx,
  native pixel 0.73 nm), 7 times more. A frame that reaches the clip level has no contrast, so the exposure is set from
  the measured count rate to reach about 75-80 % of the clip. Consequently the ONE wide-field frame (the whole window,
  low magnification of the same lens mode) is used only as a MAP; the particles are detected on tiles taken at the start
  magnification, with a Gaussian smoothing matched to the smallest wanted size (sigma = 0.2 x lower size limit, 1.5-5 px)
  that averages the shot noise over the particle area.
- Placement without trusting the stage: the stage lands tens of percent away from the commanded move and its gain differs
  between moves. So every tile is registered (normalised cross-correlation of band-passed images, shrunk to the pixel size
  of the map, search +-1.5 um around the stage-predicted place) to the map, and the positions are computed from the
  registered tile centre, the camera pixel size and the measured axes. A tile that does not register (quality < 0.2) is
  dropped and reported (ok False), never placed from the stage read-out.
- Frame of the positions = stage read-out + position in the image. A change of magnification moves and may rotate the
  image (magnification dependent image offset and rotation), so the map is registered to a reference image of the
  start view taken at the start magnification BEFORE any stage move (shift and a few trial rotations; zero rotation is
  kept unless a rotation clearly wins). The displacement of the start-view centre inside the map is the origin of all
  positions.
- Image axes versus stage axes (rotation, mirror) are measured from the image shifts of a small x move and a small y move
  of the stage at the start magnification (cross-correlation). The direction of the x move gives the rotation, the y
  move the mirror sign; the y move also enters the tile prediction (stage gain and shear are measured, not assumed).
  Length scale = pixel size reported by the camera.
- Ignored on purpose (with the size of the effect on a real instrument): drift (0.1-1 nm/s over a 4 s tile exposure is a
  few nm, below the smoothing of 3-7 nm and well below the tolerance); spherical aberration and defocus (the Fresnel
  fringe width sqrt(lambda dz) is about 1.6 nm at dz = 1 um and 200 kV, smaller than the smoothing, so the blob area
  changes by less than a pixel; the focus is therefore not touched); lens hysteresis of the magnification change and the
  magnification dependent image offset (covered by registering the tiles to the map); stage backlash (covered by the
  registration); beam damage (the dose per tile is set by the clip level; it is that of an ordinary image at this
  magnification).
- Size: the blob is cut at 30 % of its own depth after the smoothing. A particle of a few pixels comes out as large as
  the smoothing kernel, so the measured area-equivalent diameter is inverted with a forward model computed inside the
  skill (synthetic flat discs of known diameter, same pixel size, same smoothing, same cut). The smoothing makes the
  edge uncertain by about 0.75 sigma_s pixels; this is added to the requested size range. Elongated blob (aspect >= 2):
  a cylinder lying on the film (diameter of the volume-equivalent sphere); compact blob: projected-area diameter
  times 1.05 (1.00 for a sphere and 1.10 for a cube lying on a face; the rest is inside the uncertainty).
  Known limit: crystals whose contrast is below the noise are not seen (recall below 1), and the bin of the
  illumination estimate (16 x 16 px, median) is smaller than the largest wanted particles only for sizes above 350 nm.

Procedure
1. Remember intensity, magnification and stage. Light the frame at the start magnification (intensity scan).
2. Reference image of the start view (1024 px). Test moves in x and y -> image axes and stage matrix. Back to the start.
3. Lower the magnification to the value whose frame covers the window (same lens mode), step the intensity up until
   lit, take ONE 2048 px map frame (exposure from the measured count rate), register it to the reference -> origin
   and rotation change.
4. Back to the start magnification and lit intensity. For a grid of tiles (pitch 0.63 field of view, 3 x 3 for a +-3 um
   window): command the move computed from the measured stage matrix, take a 2048 px tile (exposure from the count
   rate of the reference), register it to the map, detect dark blobs, convert to nm in the start frame.
5. Merge the duplicates in the tile overlaps (keep the blob farthest from its tile edge), keep what matches size_nm /
   aspect inside the window. Restore magnification, intensity and stage position. Return positions and the measured
   quantities (axes, gains, registration qualities, tile deviations from the prediction, exposures, counts).
"""'''
open(P, 'w').write(s[:i] + DOC + s[j:])
print('doc replaced')

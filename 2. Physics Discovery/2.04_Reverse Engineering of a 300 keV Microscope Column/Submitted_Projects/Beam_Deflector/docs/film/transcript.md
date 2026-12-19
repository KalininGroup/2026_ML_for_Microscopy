# Geometry · Transcript

William Suan · 2:58

**00:00.3**  Can a microscope locate the part that bends its beam?

**00:03.7**  Our algorithm locates a simulated microscope's beam deflector. In four views, we measure where each spot lands and how wide it is.

**00:12.7**  Adding width and recalibrating cut the average position error by twenty-three percent compared with displacement alone.

**00:21.0**  Where along the beam does it bend? A ray's sideways shift equals its slope times the distance left to travel.

**00:28.5**  Move the bend halfway toward the detector and double the slope. The electron lands in the same place.

**00:36.3**  Now look down the beam. An aperture blocks electrons on one side.

**00:41.8**  The spot's center moves, even though the central ray stays put.

**00:46.4**  The spot narrows. Its width helps predict the error in our ray model.

**00:52.1**  Same center, different widths. Displacement alone gives both spots the same correction. Our fit can tell them apart.

**01:02.1**  We vary the lenses to separate position from strength. Our solver estimates fifty-two properties from a hundred and two images.

**01:11.5**  On thirty-two separate simulated microscopes with known settings, we trained one ridge regression per view.

**01:19.0**  Each linear model predicts the ray's radial error from the spot's displacement and width.

**01:25.1**  We subtract that bias before fitting the deflector's position and strength.

**01:30.4**  In the final four views, watch the predicted rings approach the measured centers.

**01:36.2**  Each curve links positions and strengths that fit equally well.

**01:41.0**  Rotation leaves distance unchanged, so we fit the angle on its own.

**01:46.3**  We tested both methods on the same images of sixty-three other simulated microscopes.

**01:52.7**  Regression on displacement alone missed the position by five hundred eighty-two micrometers on average.

**02:00.0**  Our fit added width and recalibration, bringing that down to four hundred forty-eight micrometers.

**02:08.1**  The improvement held up when we resampled whole instruments.

**02:13.0**  Position improved on forty-two, tied on two, and got worse on nineteen.

**02:20.0**  Across all fifty-two properties the score rose slightly. Most of the gain came from the deflector's position.

**02:27.7**  Our intervals covered the true position on fifty-four of sixty-three instruments, down from fifty-five.

**02:35.9**  Say an alignment needs precision within two hundred micrometers. None of our position intervals was that narrow.

**02:44.2**  Spot width helps without extra images. For a critical alignment, we would still check the position independently.

**02:52.3**  The paper and solver are in the repository.

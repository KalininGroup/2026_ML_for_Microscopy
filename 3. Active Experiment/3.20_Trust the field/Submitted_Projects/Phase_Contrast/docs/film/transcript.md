# Holography · Transcript

William Suan · 2:58

**00:00.3**  One recording of magnetite. Two opposite signs for the same phase difference.

**00:05.7**  Taking more pictures can't fix a misaligned reference.

**00:09.3**  Our software checks alignment, then decides whether to report, collect another pair, or stop without a reading.

**00:15.9**  In simulation, our boosted trees used thirteen and a half percent fewer frames than a quadratic forecast.

**00:23.9**  Look at these stripes. Each pair contains a view through the specimen and a vacuum reference.

**00:30.4**  The colors show phase, the offset between the waves. Our reading is the mean phase on the right minus the mean on the left.

**00:39.0**  Here, the Fourier peaks are one bin apart.

**00:42.7**  Centering them separately adds a false slope across the image.

**00:47.0**  With a sixty-four-bin aperture, correcting it brings the readings within one milliradian. We still don't know the true sign.

**00:56.0**  To see whether we stop at the right time, we need a known answer. So we replay simulated exposures.

**01:04.6**  We combine aligned waves, giving clearer stripes more influence.

**01:10.0**  After four, eight and sixteen pairs, we check a signal score. Sixty-four lets us report.

**01:17.8**  Below that, our trees predict whether more frames could help.

**01:22.2**  Here they continue twice. At sixteen pairs we report, within one milliradian of the truth.

**01:30.1**  But watch these two recordings. Our forecast declines both after just four pairs.

**01:36.2**  Only the full replay reveals what we missed. The first eight pairs are identical. Then one brightens enough to report.

**01:45.9**  Across nineteen thousand two hundred simulated attempts, we held the reconstruction and reporting rule fixed.

**01:54.0**  Our trees used thirteen and a half percent fewer frames than quadratic logistic regression, with fourteen fewer reports.

**02:03.9**  Both made two errors larger than thirty milliradians.

**02:08.5**  Almost all the savings came from stopping sooner on attempts both declined.

**02:14.9**  What improved accuracy? At the same eight thousand and two reporting stops, averaging phase maps gave five hundred twenty-three large errors.

**02:25.3**  Combining aligned, weighted waves before extracting phase gave two.

**02:32.2**  We declined fifty-eight percent overall. At the simulator's default setting, we declined all six hundred attempts.

**02:40.5**  A fixed sixteen pairs gave six hundred readings within tolerance at the same cost.

**02:48.2**  Check the reference first. Then test whether a fixed schedule already does the job. Our notebook shows how.

# Sparse STEM · Transcript

William Suan · 2:58

**00:00.3**  Can we find defects in a crystal when four out of five pixels are missing?

**00:05.0**  Our convolutional network ranks likely defects directly from sparse measurements.

**00:10.1**  Compared with filling gaps from nearby pixels first, we saved twenty-seven percent of CPU processing time on simulated crystals, with similar detection scores.

**00:21.4**  We tested our direct detector against that local filling method and Fourier filling, which uses the repeating crystal pattern.

**00:29.8**  All three detectors saw the same measured pixels.

**00:34.6**  Look at these two zeros. After we center the data, an average reading becomes zero. We also put zero in every gap.

**00:43.6**  A second grid marks which pixels we measured.

**00:47.9**  Our network reads each patch of values and mask bits together.

**00:52.7**  It looks for breaks in the crystal pattern.

**00:55.8**  A peak marks a candidate. Two offsets refine its position.

**01:01.3**  A hit must fall within three pixels of an annotation. Each prediction and each annotation can match only once.

**01:10.3**  This call matched. The one above it was a false alarm.

**01:15.8**  So what work did we save? Local filling estimates each missing pixel from its measured neighbors before detection.

**01:24.5**  We checked archived results on twenty-one simulated fields, each with and without added noise.

**01:31.6**  At twenty percent sampling, our direct detector took fifty-two milliseconds per field on one CPU thread. Local filling plus detection took seventy-one.

**01:44.2**  Across both views, we found seventeen more matches and made twenty-five fewer false calls than local filling.

**01:52.9**  The F one score balances misses and false alarms. The difference stayed within our one-point tolerance.

**02:01.4**  Fourier filling located its own matches slightly more precisely, but took twice as long.

**02:09.3**  We wanted to find three in four defects and have nine in ten calls be correct.

**02:15.1**  Twenty percent was the first tested fraction to pass when we pooled both views.

**02:22.0**  With added noise alone, precision at that setting was eighty-nine point seven percent. None of the five fractions met both targets.

**02:32.0**  In another noisy simulation, the same cutoff flagged fifty of eighty intact fields.

**02:39.4**  For a fast shortlist, the direct approach worked well. On a new instrument, first check known defects and intact fields.

**02:48.7**  The notebook checks saved network results. A separate physical example shows how to load a scan.

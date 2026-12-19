# 2.4 Notes

## Rules of Dec 16 and the organisers' server

- **Rules of Dec 16** (kit commit 32a3b28, EDMORE 2a342b2): the organisers run `solve.py` on three secret columns per level, with at most 3000 full acquisitions and 1.5 h each. An image of ours costs half an acquisition, so we use 30. The cost does not enter the score; it only breaks ties. From a clean copy on their new server, one more unseen column (seed 401) scores 0.997 in 14 minutes with 4 processes. The other results come from the previous version (7043f1d, EDMORE 82263a1), whose optics are the same.

## Development seeds

- Seeds 3 and 101-109 were used for development; their scores with the first version (one failure, 0.456 on seed 104) are in `results/first_version/`.

## Notes on the results

- The default settings never kick the beam above the specimen. They are made for an analysis that also uses the specimen image, which we do not.
- All 18 parameters come out "well" determined, as in the organisers' reference. The least certain are the positions along the column.

## Level 1 hidden parameters, in detail

Particle accelerators are calibrated this way (LOCO): kick the beam, record it, fit the magnets.

## Detail of the two errors found

- **Two errors of ours, found and corrected.** (a) Too few rays in the model: lens positions up to 3.4 sigma off on two development columns. (b) A beam smaller than one camera pixel gives its centre only to the pixel (56 um), but we assumed 1.5 um. On a column at the edge of the tolerance, two such images of 60 left only 11 of 18 values inside 2 sigma, and chi2 (1.2) did not warn. These images now count with the pixel error; no constant was tuned.

## Columns at the edge, full text

- **Columns at the edge** (our simulation, all 18 numbers at ±2.5 sigma): after the correction the same column gives 18 of 18 values inside 2 sigma (largest error 0.023 prior sigma), and so does a new one (0.018).

## The two errors, full text

- **Two errors of ours, found and corrected:** too few rays in the model (lens positions up to 3.4 sigma off on two development columns), and a beam smaller than one camera pixel, whose centre we assumed to 1.5 um while the pixel is 56 um. On a column at the edge of the tolerance, two such images of 60 left only 11 of 18 values inside 2 sigma, and chi2 (1.2) did not warn. These images now count with the pixel error; no constant was tuned.
- Seeds 201-206 were scored before the second correction. Only one of those fits has such images (random settings, seed 203); it was repeated. This is why the blind repeat exists.

SYNAPTIC VESICLES
=================
Remake:  python main.py rank --only vesicles
Run:     2026-12-17 01:59   (device: cuda)
Data:    47 volumes, 376 candidates

WHAT THE FILES MEAN

ranking_CryoET_all.csv
    THE SUBMISSION FILE. One column, "file". Candidates are grouped by volume,
    and within each volume the best candidate comes first. Rankings are only
    meaningful inside one volume: never compare a file of CryoET001 with a file
    of another volume.

ranking_CryoET/<volume>.csv
    The same ranking, one file per volume.

scores_CryoET.csv
    Everything behind the ranking, one row per candidate:
      volume_id   the volume (the ROI) the candidate belongs to
      file        the candidate's mask file
      score       the estimated Dice with the (unknown) ground truth, 0 to 1.
                  An estimate, not a measurement: use it for ordering.
                  Higher is better. Only compare scores inside one volume.
      rank        1 = best in its volume
      pca_score   a score that needs no ground truth: the main
                  pattern in the shape measurements. Only a cross-check.
      broken      True if the file could not be read; it is ranked last
      the other columns are the shape measurements the score is made from,
      as shares of the candidate's own size (see README.md of the repo,
      HOW IT WORKS)
      photo_contrast  how much darker the image is under the mask than just
                  around it, in standard deviations. Vesicle membranes are
                  dark, so a well placed mask has about 1; about 0 means it
                  sits in the wrong place.
      misplaced   True if photo_contrast is below 0.55 x the median of its
                  volume. Such a candidate is ranked normally but should be
                  looked at by a person.

CROSS-CHECK (PCA)
    It disagrees with our order in: CryoET002.
    Look at these ROIs by eye (python main.py look).

QUALITY ALARM
    Failed its test in 'validate' (see results/validation/report.txt), so
    it is left out. The score is RELATIVE ONLY: it orders the candidates
    of a ROI, but cannot say whether a candidate is good on its own.

WARNINGS (please look at these candidates)
    CryoET002: the PCA cross-check disagrees with our order, please look at it by eye

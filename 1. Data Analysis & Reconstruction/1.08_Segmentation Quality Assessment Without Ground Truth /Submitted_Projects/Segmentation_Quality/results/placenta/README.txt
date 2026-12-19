PLACENTA
========
Remake:  python main.py rank --only placenta
Run:     2026-12-17 03:04   (device: cuda)
Data:    20 volumes, 200 candidates

WHAT THE FILES MEAN

ranking_WL_all.csv
    THE SUBMISSION FILE. One column, "file". Candidates are grouped by volume,
    and within each volume the best candidate comes first. Rankings are only
    meaningful inside one volume: never compare a file of WL001 with a file
    of another volume.

ranking_WL/<volume>.csv
    The same ranking, one file per volume.

scores_WL.csv
    Everything behind the ranking, one row per candidate:
      volume_id   the volume (the ROI) the candidate belongs to
      file        the candidate's mask file
      score       an estimate of how high the candidate ranks among the
                  candidates of its volume, 0 (worst) to 1 (best).
                  Higher is better. Only compare scores inside one volume.
      rank        1 = best in its volume
      pca_score   a score that needs no ground truth: the main
                  pattern in the shape measurements. Only a cross-check.
      broken      True if the file could not be read; it is ranked last
      the other columns are the shape measurements the score is made from,
      as shares of the candidate's own size (see README.md of the repo,
      HOW IT WORKS)

CROSS-CHECK (PCA)
    It agrees with our order in every ROI.

QUALITY ALARM
    Failed its test in 'validate' (see results/validation/report.txt), so
    it is left out. The score is RELATIVE ONLY: it orders the candidates
    of a ROI, but cannot say whether a candidate is good on its own.

WARNINGS
    none

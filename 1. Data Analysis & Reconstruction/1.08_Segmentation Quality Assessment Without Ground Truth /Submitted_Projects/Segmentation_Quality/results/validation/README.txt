VALIDATION
==========
Made by: python main.py validate   (run 'python main.py evaluate' first)
Run:     2026-12-17 03:04

Every number here comes from ROIs or images that the tested model never saw in
training. Few ROIs have ground truth (vesicles 5, placenta 2),
so all numbers are rough, and the judges' hidden 90% will likely score lower.

report.txt
    Everything below in words, per dataset:
      Spearman    how well our order matches the true order within one ROI
                  (1 = same order, 0 = random). Mean and range over the ROIs.
      nested      the same, with the tree settings chosen inside the loop on the
                  other ROIs only: the honest estimate. The ranking itself keeps
                  today's settings (frozen).
      Dice lost   true best Dice minus the true Dice of our first choice.
      baselines   random order, and ranking by labelled volume alone.
      PCA         a score that needs no ground truth; where it
                  disagrees with ours, look at that ROI by eye.
      deleted vesicles, damage left out, image measure: the robustness
                  tests.
      quality alarm: estimates each candidate's Dice on its own and flags poor
                  ones (true Dice below 0.8) for an expert. If it fails its test,
                  the 3D score counts as relative only.
      lamellae    proofread label found, shuffled answers (should fall to about
                  25%), each segmentation model left out, and the alarm.

per_roi_<dataset>.csv     the ranking numbers of every held-out ROI
alarm_<dataset>.csv       every held-out candidate: true and estimated Dice,
                          and whether the alarm flagged it
alarm_verdicts.csv        whether each 3D alarm passed (used by 'rank')
risk_coverage.png         accept candidates from most to least trusted: the
                          lower the curve, the better the alarm orders them

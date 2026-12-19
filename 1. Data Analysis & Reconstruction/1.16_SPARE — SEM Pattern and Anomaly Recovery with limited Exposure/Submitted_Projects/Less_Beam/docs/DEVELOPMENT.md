# Development record (Pattern 2)

Scores are from the challenge leaderboard scorer. Each row is a change we tested; not every row changes only one thing.

| Step | Score |
|---|---|
| Denoiser with 30% of the noisy average mixed back | 45.00 |
| Same image method, 3 frames | 50.30 |
| 1 frame | 66.15 |
| Removed one false defect | 67.26 |
| No noise mixed back | 74.04 |
| More noise mixed back (worse) | 61.20 |
| Added clipping correction (slot 3) | 77.07 |
| Two-filter average, stronger correction (slot 7) | 79.56 |
| Slightly more smoothing | 79.62 |
| Stronger contrast correction (worse) | 76.38 |
| Less smoothing around defects (worse) | 72.73 |
| Final: three filters and further refinements (submission #303) | **80.24** |

## Lessons
- Using fewer frames mattered most.
- Adding noise back lowered the score.
- Our offline estimates did not predict the scorer well, because the reference is hidden.
- Some early runs failed the SSIM and defect F1 thresholds; one failed because the script used the wrong command-line arguments.

A small CNN trained on synthetic images was also tried late on. It is not part of the submitted entry.

# Results of this run

Made by `AFM_Trust_Score.ipynb`. Every number below was computed, none was typed.

## Real scans

- count: 40
- score min: 84.507
- score max: 91.354
- score median: 89.526
- agreement min: 0.834
- agreement max: 0.941
- roughness added by non-repeating signal, % (min, median, max): 3.09, 4.94, 9.49
- noise nm (min, max): 0.0511, 0.0738
- lag px (min, max): 1.27, 2.99
- height channel: Topography
- pixel nm: 2
- shape: (500, 500)
- lag difference right - left, px (median, max abs): 0.00535, 0.0358

## Spread of the score

- between groups (sd of means): 2.116
- inside groups (mean sd): 0.575

## Damage added to real scans

- scans: Diana_A_2, Bob_B_3, Clara_B_4, Albert_A_1, Bob_B_25
- trials: 25
- score falls at every step: 23
- severe below untouched: 25
- mean score, interference: 90.2, 88.3, 84.3, 71.7, 16.1
- mean score, line_jumps: 90.2, 89.4, 86.8, 80.5, 69.3
- mean score, noise: 90.2, 87.5, 80.6, 63, 38.8
- mean score, scars: 90.2, 78.8, 66.8, 45.8, 12.5
- mean score, slow_feedback: 90.2, 90.1, 90, 88.9, 85.4

## Tip indicator on blunted real scans

- radius 0 nm: score, width across %, width along %, roughness %: 90.2, 0, 0, 0
- radius 20 nm: score, width across %, width along %, roughness %: 91.5, 22.3, 2.94, -5.72
- radius 50 nm: score, width across %, width along %, roughness %: 91.5, 54.4, 13.1, -12.9
- radius 100 nm: score, width across %, width along %, roughness %: 90.3, 96.7, 29.8, -20
- radius 200 nm: score, width across %, width along %, roughness %: 88.5, 159, 55.9, -27.2
- radius 0 nm, verdicts: no widening, no widening, no widening, no widening, no widening
- radius 20 nm, verdicts: tip may be blunter, tip may be blunter, tip may be blunter, tip may be blunter, tip may be blunter
- radius 50 nm, verdicts: tip may be blunter, tip may be blunter, tip may be blunter, tip may be blunter, tip may be blunter
- radius 100 nm, verdicts: tip may be blunter, tip may be blunter, tip may be blunter, tip may be blunter, tip may be blunter
- radius 200 nm, verdicts: tip may be blunter, tip may be blunter, tip may be blunter, tip may be blunter, tip may be blunter

## Tip indicator along the real series

- Albert: largest change across %, verdicts: 3.53, no widening
- Bob: largest change across %, verdicts: 3.57, no widening
- Clara: largest change across %, verdicts: 2.46, no widening
- Diana: largest change across %, verdicts: 4.49, no widening

## Simulation

- score, as acquired: 0.778
- rival, as acquired: 0.689
- score, jumps removed: 0.853
- rival, jumps removed: 0.869
- gain as acquired (value, low, high): 0.0892, 0.0346, 0.141
- gain jumps removed (value, low, high): -0.015, -0.0506, 0.0204
- with lag: score, rival: 0.793, 0.736

## Blind test on simulated scans

- scans: 140
- fixed rules: right, low, high: 0.564, 0.482, 0.644
- decision tree: right, low, high: 0.979, 0.939, 0.993
- claude-opus-5-5: right, low, high: 0.871, 0.806, 0.917
- claude-sonnet-5-5: right, low, high: 0.807, 0.734, 0.864

## Claude on the real scans

- scans read three times: 40
- same answer three times: 1.000
- usable for roughness (majority): 21
- Albert: line_jumps: 8
- Bob 1-8: line_jumps: 8
- Bob 19-26: line_jumps: 8
- Clara: line_jumps: 8
- Diana: line_jumps: 8

## The score as a reward (toy microscope)

- ceiling of the score: 0.937
- best possible: 0.956
- average setting: 0.754
- rank correlation score/fidelity over settings: 0.865
- Bayesian optimisation, 8 scans: 0.919
- Bayesian optimisation, 15 scans: 0.930
- Bayesian optimisation, 30 scans: 0.933

## Duel, 8 scans

- samples: 20
- start: 0.744
- Claude: 0.938
- Bayesian optimisation: 0.919
- random search: 0.910
- random in a sensible range: 0.933
- ceiling of the score: 0.937
- best possible: 0.956
- Claude - Bayesian optimisation (mean, low, high): 0.0197, 0.00548, 0.0344
- Claude - random search (mean, low, high): 0.0281, 0.00761, 0.0542
- Claude - random in a sensible range (mean, low, high): 0.00489, -0.00126, 0.0121

## Cost

- US$ spent on Claude in this run: 7.834

# TEM-view at the Machine Learning for Microscopy Hackathon 3

Find the original problem source here: [https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/main/challenges/01-twin-vs-reality/README.md](https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/main/challenges/01-twin-vs-reality/README.md)

All code and the resulting profile JSON can be found in `solutions/`. A final python script that combines all models is given as `solutions/fit_mystery.py`. Notebooks were the primary place for code development throughout this project and may therefore contain plenty of relevant details for the development of these models. The most accurate documentation for this project can be found in [on Google Drive](https://drive.google.com/file/d/1pomvEVV-zqMooiVtU-MWTKamlEZ8X41C/view?usp=drive_link). 

Below is an example of dummy training and testing. The four trained models typically evaluate all parameters in around 6 seconds on my machine (AMD Ryzen 9 7900X, no GPU). Training was preformed on a CPU for this challenge.

```bash
> cd solution && uv run python -X utf8 fit_mystery.py --selftest --n-test 100 --n-eval 50
synthetic truth: {'CsUnc': 1.12, 'Cc': 2.1719, 'dE': 1.0415, 'convTEM': 0.0657, 'magCal': 1.0296, 'camLCal': 0.9928, 'ellip': 0.0357, 'ellipAng': 11.6772, 'sourceSize': 1.4925, 'scanAspect': 0.9743, 'scanShear': -2.3442}

simulating focal (500)

simulating diff (1000)

simulating haadf (1000)

== focal: 400 train / 100 test simulations (0 failed featurization)
 Training neural network. Epochs trained: 84
Neural network successfully converged after 84 epochs.
  field      held-out score  cover68   (cover68 should be near 0.68)
  CsUnc                77.7     0.82
  Cc                   26.3     0.66
  dE                   22.1     0.70
  convTEM              23.7     0.60
  observed data: max |z| = 2.6 relative to the training features (>~6 means out of range)
  CsUnc      -> 1.1182   (posterior median 1.1168, std 0.0586)
  Cc         -> 2.1999   (posterior median 2.2087, std 0.449)
  dE         -> 0.94006   (posterior median 0.82682, std 0.251)
  convTEM    -> 0.096465   (posterior median 0.093069, std 0.0323)

== diff: 900 train / 100 test simulations (0 failed featurization)
 Training neural network. Epochs trained: 63
Neural network successfully converged after 63 epochs.
  field      held-out score  cover68   (cover68 should be near 0.68)
  camLCal              84.7     0.68
  ellip                65.5     0.56
  ellipAng             76.9        -
  observed data: max |z| = 6.9 relative to the training features (>~6 means out of range)
  camLCal    -> 0.99156   (posterior median 0.99156, std 0.00232)
  ellip      -> 0.035493   (posterior median 0.03537, std 0.00242)
  ellipAng   -> 12.5   (posterior median 12.494, std 1.91)

== haadf_moments: 897 train / 100 test simulations (3 failed featurization)
 Training neural network. Epochs trained: 53
Neural network successfully converged after 53 epochs.
  field      held-out score  cover68   (cover68 should be near 0.68)
  scanAspect           40.6     0.72
  scanShear            44.5     0.64
  observed data: max |z| = 2.1 relative to the training features (>~6 means out of range)
  scanAspect -> 0.98297   (posterior median 0.98217, std 0.00794)
  scanShear  -> -2.4091   (posterior median -2.3696, std 0.336)

== haadf_polar: 897 train / 100 test simulations (3 failed featurization)
 Training neural network. Epochs trained: 71
Neural network successfully converged after 71 epochs.
  field      held-out score  cover68   (cover68 should be near 0.68)
  magCal                8.4     0.64
  sourceSize           57.3     0.66
  observed data: max |z| = 3.7 relative to the training features (>~6 means out of range)
  magCal     -> 0.97501   (posterior median 0.98782, std 0.041)
  sourceSize -> 1.4158   (posterior median 1.3735, std 0.241)

wrote mystery-A.profile.json with ['Cc', 'CsUnc', 'camLCal', 'convTEM', 'dE', 'ellip', 'ellipAng', 'magCal', 'scanAspect', 'scanShear', 'sourceSize']
{
 "total": 56.6,
 "per_parameter": {
  "CsUnc": 96.5,
  "Cc": 82.9,
  "dE": 28.2,
  "convTEM": 12.8,
  "magCal": 0.0,
  "camLCal": 78.4,
  "ellip": 94.8,
  "ellipAng": 84.8,
  "sourceSize": 46.4,
  "scanAspect": 17.5,
  "scanShear": 80.6
 }
}

```

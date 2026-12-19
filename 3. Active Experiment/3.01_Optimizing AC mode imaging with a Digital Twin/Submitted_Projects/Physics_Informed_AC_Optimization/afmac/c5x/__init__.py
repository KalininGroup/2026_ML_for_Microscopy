"""Challenge 5 (rework): sample-independent tip-radius estimation.

Separation of components (leakage control):
  data.py      loads saved measurements; true radii / sample parameters go to a separate
               ``label`` field that only calibration fitting and scoring read.
  features.py  physics-informed features from permitted channels (MinForce, MaxForce,
               Phase, Amplitude, Height; trace and retrace) - no label access.
  calib.py     builds calibration curves from labelled TRAINING observations only.
  models.py    estimators A-E (A = the original tipest inversion).
  geometry.py  blind tip reconstruction (Villarrubia) and synthetic tests.
  estimate.py  the unknown-sample estimator on the twin: reads only permitted channels,
               the probe's name and its nominal lever calibration; never the tip.
Scoring against true radii lives in scripts/c5x_offline.py and scripts/c5x_blind.py.
"""

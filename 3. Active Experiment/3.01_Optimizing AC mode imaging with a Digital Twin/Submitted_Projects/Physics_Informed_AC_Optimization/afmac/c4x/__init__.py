"""Challenge 4, self-tuning feedback: a separate, selectable implementation.

Layers (each in its own module):
  instrument communication  afmac.client / afmac.core (shared, unchanged)
  line driving + accounting drive.py
  observables -> features   features.py   (instrument channels only)
  diagnosis                 states.py     (overlapping feedback states with evidence)
  model identification      rls.py        (recursive least squares)
  initial tuning            init.py       (operating point + gain search, B and C variants)
  online control            control.py    (fixed, A-like, B, C, D final-frame controllers)
  orchestration             runner.py
  offline toy plant         toy.py        (tests only)
Benchmark sample generation and offline scoring (Truth) live in scripts/, never here.
The twin exposes one feedback parameter, the integral gain (0-100); there is no
proportional or derivative gain and no bandwidth setting.  Between lines a program can
change setpoint_ac, drive_amp, gain, scan_rate (and drive_freq, phase_offset, scan_angle).
"""

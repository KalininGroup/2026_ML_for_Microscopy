# s2_subframe_fit

Petar's method. A fixed focus stack per task (height range and step read off practice seed 3), then band-pass focus
energy, a Gaussian fit of the focus peak between frames and edge-aware smoothing of the height map
(`reconstruction/s2.py`). Few frames, so little instrument time; the fixed range can miss the surface on other seeds.

"""Loop6/try2: build try2/skill.py from try1/skill.py by exact text patches (development helper).
Patch 1: probe pixel size is scaled with the size of the image actually returned (try1 assumed the requested 256 px, the
camera returned 512 px, so the pixel size was half the real one and the defocus rule never acted).
Patch 2: docstring numbers for the voltage the instrument reports (300 kV)."""
B = 'results/factory_runs/1218-024614_find_particles_X2/loop6/find_particles/'
src = open(B + 'try1/skill.py').read()


def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:60])
    src = src.replace(old, new)


rep('''    px_probe = None
    try:
        d, px = _grab(m, 256, 0.05)
        px_probe = px
''', '''    px_probe = None
    n_probe = None
    try:
        d, px = _grab(m, 256, 0.05)
        px_probe = px
        n_probe = d.shape[1]            # the camera may return another size than requested: use the returned one
''')
rep('''        if px_probe is not None:
            px_n = px_probe * 256.0 / n            # same field of view, n pixels across
''', '''        if px_probe is not None and n_probe:
            px_n = px_probe * float(n_probe) / n   # same field of view, n pixels across
''')

rep('''  Defocus (relative to the start): the fringe period is sqrt(2 lambda df), with lambda from the accelerating voltage
  (read from the instrument; 200 kV is assumed and flagged if it is not reported). At the default -3 um and 2.9 nm/px
  the period is 1.3 px, below Nyquist, so a weak outline (a light cube) is a dotted line that the threshold breaks
  up. When the smallest wanted dimension is at least FRINGE_ROOM fringe periods (large compact particles, e.g. a
  40-120 nm round query) the defocus is increased until the period is FRINGE_PERIOD_PX = 1.7 px (about -5 um here);
  the doublet becomes thicker (about 10 nm), which is why small particles and thin rods keep -3 um. Evidence is
  from the twin only (one tile of a round 40-120 nm specimen: F1 0.64 at -5 um against 0.48 at -3 um and 0.20 at
  -1.5 um, same exposure); the two constants are geometric choices, not fitted per seed, and are returned with the
  result (defocus_applied_um, fringe_period_nm, acceleration_voltage_v).
''', '''  Defocus (relative to the start): the fringe period is sqrt(2 lambda df), with lambda from the accelerating voltage
  (read from the instrument; 200 kV is assumed and flagged if it is not reported). At the default -3 um and 2.94 nm/px
  the period is 3.4 nm = 1.2 px at 300 kV (the voltage the twin reports; 3.9 nm = 1.3 px at 200 kV), below Nyquist
  (2 px), so a weak outline (a light cube) is a dotted line that the threshold breaks up. When the smallest wanted
  dimension is at least FRINGE_ROOM fringe periods (large compact particles, e.g. a 40-120 nm round query) the
  defocus is increased until the period is FRINGE_PERIOD_PX = 1.7 px (about -6.3 um at 300 kV and 2.94 nm/px, -5 um
  at 200 kV); the doublet becomes thicker (about 9 nm instead of 7 nm, measured), which is why small particles and thin
  rods keep -3 um. The pixel size used here comes from a small probe image; it is scaled with the size of the image
  the camera actually returned (it may differ from the size requested), and the period used is returned. Evidence is
  from the twin only (full runs on one round 40-120 nm specimen, F1 about 0.60 at -5 and -6.3 um against about 0.50
  at -3 um; the F1 is flat between -5 and -8 um); the two constants are geometric choices, not fitted per seed, and
  are returned with the result (defocus_applied_um, fringe_period_nm, acceleration_voltage_v).
''')
rep('''    """(defocus in um relative to the start, fringe period in nm, defocus at which the fringe is sampled in um).
    Under-focus fringes have the period sqrt(2 lambda df). At -3 um and 2.9 nm/px (200 kV) it is 3.9 nm = 1.3 px, i.e.
    below Nyquist, and a weak outline appears as a dotted line that the threshold breaks up; a defocus with a period''',
    '''    """(defocus in um relative to the start, fringe period in nm, defocus at which the fringe is sampled in um).
    Under-focus fringes have the period sqrt(2 lambda df). At -3 um and 2.94 nm/px it is 3.4 nm = 1.2 px (300 kV) or
    1.3 px (200 kV), i.e. below Nyquist, and a weak outline appears as a dotted line that the threshold breaks up; a defocus with a period''')
open(B + 'try2/skill.py', 'w').write(src)
print('written', len(src))

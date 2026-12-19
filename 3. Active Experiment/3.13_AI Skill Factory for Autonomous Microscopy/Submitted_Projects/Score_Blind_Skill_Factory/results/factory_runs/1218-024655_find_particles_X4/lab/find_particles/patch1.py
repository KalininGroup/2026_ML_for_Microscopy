"""Build loop4/try1/skill.py from loop1/try3/skill.py with small, targeted edits (see docstring of the new file)."""
R = "results/factory_runs/1218-024655_find_particles_X4/"
s = open(R + "loop1/find_particles/try3/skill.py").read()


def rep(old, new):
    global s
    assert old in s, old[:60]
    s = s.replace(old, new)


rep('''- At the end the stage position, magnification, condenser intensity and defocus are put back to their start values.
''', '''- At the end the stage position, magnification, condenser intensity and defocus are put back to their start values;
  the result lists only the items whose restore actually succeeded.
- Tile step: 2/3 of the field of view that is MEASURED (pixel size x pixels of the flooding image), not a fixed
  2000 nm, so that the overlap (33 % of a field) stays the same on another camera or magnification.
- Why this design: a plain baseline sets an absolute read-back of -3 um from an arbitrary start, so its true
  under-focus was only 1.7-2.1 um in three seeds (the halo, and with it every size factor, changes by +-40 %) and it
  never restored defocus / intensity / magnification. Here the focus is found from the images first, the working
  defocus is a fixed step below it, touching particles are cut at their neck, and the instrument is put back.
''')
rep('''    it = float(i_start)
    lit = 0.0
    for _ in range(14):
        d, _px = _grab(m, 256, 0.05)
        lit = _lit_fraction(d)''', '''    it = float(i_start)
    lit = 0.0
    px256 = None
    for _ in range(14):
        d, px256 = _grab(m, 256, 0.05)
        lit = _lit_fraction(d)''')
rep('''    return it, lit


def _find_focus''', '''    return it, lit, px256


def _find_focus''')
rep('''value, lit).""" ''' if False else '''until the whole camera field is lit; returns (value, lit)."""''',
    '''until the whole camera field is lit; returns (value, lit, pixel size in m of the
    256 px image)."""''')
rep('step_nm=2000.0, n=1024', 'step_nm=None, n=1024')
rep('''    it_used, lit = i0, 0.0
    try:
        it_used, lit = _flood_beam(m, i0)
    except Exception:
        notes.append("flooding the beam failed")''', '''    it_used, lit, px256 = i0, 0.0, None
    try:
        it_used, lit, px256 = _flood_beam(m, i0)
    except Exception:
        notes.append("flooding the beam failed")
    field_nm = px256 * 256 * 1e9 if px256 else None
    if step_nm is None:
        step_nm = (2.0 / 3.0) * field_nm if field_nm else 2000.0
        if not field_nm:
            notes.append("field of view not measured; tile step 2000 nm assumed")''')
a = s.index('    # put everything back')
b = s.index('    if px is None or len(tiles) < 2:')
new = '''    # put everything back (and remember which of the items really went back)
    restored = []
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        restored.append("stage x,y")
    except Exception:
        notes.append("could not return the stage")
    try:
        if df0 is not None:
            m.optics.focusing.tem.defocus = df0
            restored.append("defocus")
    except Exception:
        notes.append("could not restore defocus")
    try:
        m.optics.intensity = i0
        restored.append("intensity")
    except Exception:
        notes.append("could not restore intensity")
    try:
        if mag0 is not None:
            m.optics.magnification.value = mag0
            restored.append("magnification")
    except Exception:
        notes.append("could not restore magnification")

'''
s = s[:a] + new + s[b:]
rep('''    res["restored"] = "stage x,y, magnification, intensity and defocus restored to their start values"''',
    '''    res["restored"] = ", ".join(restored) + " restored to their start values"
    res["tile_step_nm"] = step_nm
    res["field_of_view_nm"] = field_nm''')
rep('''"n_images": _N_GRABS[0],
                "seconds": time.time() - t0}''', '''"n_images": _N_GRABS[0],
                "restored": ", ".join(restored), "seconds": time.time() - t0}''')
open(R + "loop4/find_particles/try1/skill.py", "w").write(s)
print("written", len(s))

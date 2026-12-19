"""mk2: build loop5/try2/skill.py from loop5/try1/skill.py by exact replacements (adds a measured focus)."""
import os
B = "results/factory_runs/1218-024655_find_particles_X4/"
s = open(B + "loop5/find_particles/try1/skill.py").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


rep('''- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the
  image is taken strongly under-focused (about 3 um below the starting read-back): Fresnel fringes outline every
  particle edge (phase contrast). The fringe halo widens every edge by about (under-focus x illumination semi-angle).
  Part of the image noise is shot noise, so a long exposure (4 s) is used.''',
    '''- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the
  image is taken strongly under-focused: Fresnel fringes outline every particle edge (phase contrast). The fringe
  halo widens every edge by about (under-focus x illumination semi-angle), so the TRUE under-focus must be known.
  The defocus read-back has an arbitrary zero (it was seen to start anywhere within about +-1.3 um of the true
  focus), so the focus is MEASURED first: the RMS contrast of a flat-fielded 512 px image is smallest at focus for
  weak-phase specimens, and a 5-point scan over +-3 um with a parabola fit gives its position (0.3 s per image).
  The working defocus is then 3.3 um below that minimum, the same in every run.
  Part of the image noise is shot noise, so a long exposure (4 s) is used.''')

rep('''- The focus is not searched: the working defocus is start read-back - 3 um. The read-back zero is not the true
  focus (it was seen to be off by about +-1.3 um on the twin), so the true under-focus is 2-4 um and the halo
  varies by about +-30 %. This is returned as "focus_measured": False.''',
    '''- The focus is a 5-point contrast-minimum scan on 512 px images; its position is uncertain by a few tens of nm
  (flat curve, image noise), i.e. well below 0.5 nm of halo per edge at a few mrad. If the minimum is not
  bracketed inside +-3 um the lowest-contrast point is used and "focus_measured": False is returned with a note.''')

rep('''def _lit_fraction(d):''', '''def _find_focus(m, df0, span_um=3.0, n_pts=5):
    """Defocus (um, relative to df0) of the RMS-contrast minimum of a flat-fielded 512 px image (parabola fit of the
    contrast variance versus defocus). Returns (vertex_um, bracketed, offsets, variances)."""
    offs = np.linspace(-span_um, span_um, n_pts)
    var = []
    for o in offs:
        m.optics.focusing.tem.defocus = df0 + o * 1e-6
        d, _px = _grab(m, 512, 0.3)
        x = d / np.maximum(ndi.gaussian_filter(d, 30), 1e-9) - 1.0
        var.append(float(x.var()))
    var = np.array(var)
    a, b, c = np.polyfit(offs, var, 2)
    if a > 0:
        v = -b / (2 * a)
        if abs(v) <= span_um:
            return float(v), True, offs, var
    return float(offs[int(np.argmin(var))]), False, offs, var


def _lit_fraction(d):''')

rep('''def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=None, n=1024, exposure=4.0,
        defocus_below_start_um=3.0, mag=20000, debug=False):''',
    '''def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=None, n=1024, exposure=4.0,
        defocus_below_focus_um=3.3, mag=20000, debug=False):''')

rep('''    try:
        if df0 is not None:
            m.optics.focusing.tem.defocus = df0 - defocus_below_start_um * 1e-6
        else:
            m.optics.focusing.tem.defocus = -defocus_below_start_um * 1e-6
    except Exception:
        notes.append("defocus not set")

    it_used, lit = i0, 0.0
    try:
        it_used, lit = _flood_beam(m, i0 if i0 is not None else 0.5)
    except Exception:
        notes.append("flooding the beam failed")
    if lit < 0.97:
        notes.append("field not fully lit (lit fraction %.2f)" % lit)
''', '''
    it_used, lit = i0, 0.0
    try:
        it_used, lit = _flood_beam(m, i0 if i0 is not None else 0.5)
    except Exception:
        notes.append("flooding the beam failed")
    if lit < 0.97:
        notes.append("field not fully lit (lit fraction %.2f)" % lit)

    # focus from the contrast minimum of the lit field, then a fixed under-focus relative to it
    focus_um, focus_ok = 0.0, False
    try:
        if df0 is not None:
            focus_um, focus_ok, _o, _v = _find_focus(m, df0)
            if not focus_ok:
                notes.append("contrast minimum not bracketed; used the lowest-contrast read-back as focus")
            m.optics.focusing.tem.defocus = df0 + (focus_um - defocus_below_focus_um) * 1e-6
        else:
            m.optics.focusing.tem.defocus = -defocus_below_focus_um * 1e-6
            notes.append("defocus read-back missing; focus not measured")
    except Exception:
        notes.append("focus scan or defocus setting failed")
''')

rep('''    res["working_defocus_um_rel_start"] = -defocus_below_start_um
    res["focus_measured"] = False
    res["halo_measured"] = False
    res["size_rule"] = "twin-calibrated RULE factors (see docstring); halo and focus not measured"''',
    '''    res["focus_vertex_um_rel_start"] = focus_um
    res["working_defocus_um_rel_start"] = focus_um - defocus_below_focus_um
    res["under_focus_um"] = defocus_below_focus_um
    res["focus_measured"] = bool(focus_ok)
    res["halo_measured"] = False
    res["size_rule"] = "twin-calibrated RULE factors (see docstring); halo not measured, focus measured"''')
os.makedirs(B + "loop5/find_particles/try2", exist_ok=True)
open(B + "loop5/find_particles/try2/skill.py", "w").write(s)
print("written", len(s))

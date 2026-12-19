"""Build loop4/try1/skill.py from loop4/try0/skill.py: no scan (rejected by the live test), but the restore report reaches the
caller, the aperture selection is put back, the unmeasured weak-contrast note is gone, and the docstring records the negative result."""
BASE = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
src = open(BASE + "loop4/find_particles/try0/skill.py").read()


def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:80])
    src = src.replace(old, new)


rep('"""find_particles v4: list the particles', '"""find_particles v9 (v8 + restore report, no defocus scan): list the particles')

rep("""Neglected on purpose: drift""", """* Tried and rejected in v9 (development, truth used only to judge it): a defocus scan before the survey. A first look at
  four frames of one round 10-30 nm seed seemed to show that particle contrast depends on defocus (dark blobs above 4 sigma
  1002 -> 3143, detection F1 0.26 -> 0.51 from +600 to -1400 nm true defocus), but the same count was lowest for the FIRST frame after
  the aperture went in, at any defocus (+600 and -800 nm both gave about 1000-1100, later frames 2100-3100), so the change was
  mostly an effect of the frame order (the first frame after an aperture / magnification change has a clean support, later
  frames are mottled), not of the focus. A skill that scored defocus by a blob-count figure of merit on 2048 px frames
  (8 frames, steps of 800 nm) found a smooth, nearly flat table (score 1047 ... 1278 over +800 ... -2800 nm), picked -2800 nm,
  and the survey there returned 1029 objects with F1 0.27 (the same seed with the start defocus: 0.42), and restoring the
  defocus readback left the true defocus 6 nm off. So the start defocus is kept and never changed. Focus quality for
  these specimens needs a figure of merit that is validated on frames of equal order / history; it is not solved here.

Neglected on purpose: drift""")

rep("""measured P. Restored at the end: magnification, intensity, objective aperture (retracted if it was retracted), stage x / y
(stage tilt and z, defocus, beam tilt and shift are never touched). Nothing raises: on failure the reason is returned with
an empty list.""", """measured P. Restored at the end and reported in `restore` (a dict that is filled in after the return value is built and reaches
the caller because it is the same object): magnification, intensity, objective aperture (selected size put back, then
retracted if it was retracted; NOT re-centred), stage x / y. Stage tilt and z, defocus, beam tilt and shift are never touched.
Nothing raises: on failure the reason is returned with an empty list.""")

rep("""    mech, mech_was_in = None, True
    n_img = [0]
""", """    mech, mech_was_in = None, True
    n_img = [0]
    restore = {}
    info["restore"] = restore
    ap0 = None
""")

rep("""        info["objective_aperture_um"] = None
        if mech is not None and not mech_was_in:
            try:
                mech.insert()
""", """        info["objective_aperture_um"] = None
        if mech is not None and not mech_was_in:
            try:
                try:
                    ap0 = mech.aperture
                except Exception:
                    ap0 = None
                mech.insert()
""")

rep("""        if want_rods or dmin < 25.0:
            notes.append("weak_contrast_class: thin rods / particles below ~25 nm are often not dark with the objective "
                         "aperture, so a low recall is expected for this request")
""", "")

rep("""        try:
            if mech is not None and not mech_was_in:
                mech.retract()
                info["aperture_state_restored"] = "retracted_again"
        except Exception:
            pass
        try:
            o.magnification.value = mag0
        except Exception:
            pass
        try:
            o.intensity = int0
        except Exception:
            pass""", """        try:
            if mech is not None and not mech_was_in:
                if ap0 is not None:
                    try:
                        mech.aperture = ap0
                    except Exception:
                        pass
                mech.retract()
                restore["aperture_state"] = "retracted_again_not_recentred"
        except Exception:
            restore["aperture_state"] = "retract_failed"
        try:
            o.magnification.value = mag0
            restore["magnification_restored"] = True
        except Exception:
            restore["magnification_restored"] = False
        try:
            o.intensity = int0
            restore["intensity_residual"] = round(float(o.intensity) - int0, 4)
        except Exception:
            pass
        try:
            ps = stage.position
            restore["stage_residual_nm"] = [round(float(ps.x) * 1e9 - p0[0], 2), round(float(ps.y) * 1e9 - p0[1], 2)]
        except Exception:
            pass""")

open(BASE + "loop4/find_particles/try1/skill.py", "w").write(src)
print("written", len(src.splitlines()), "lines")

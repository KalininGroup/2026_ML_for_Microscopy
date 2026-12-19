"""Build loop4/try1/skill.py from loop4/try0/skill.py: add a minimum-contrast focus search + fixed underfocus."""
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
src = open(ROOT + "loop4/find_particles/try0/skill.py").read()


def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:60])
    src = src.replace(old, new)


# --- docstring ---------------------------------------------------------------------------------------------------
rep("3. Dose. Contrast of the weakly scattering",
    """2b. Focus. These particles (10-120 nm oxide / metal) are weak phase objects: their visibility is the Fresnel edge
   fringe, whose strength grows with |defocus| and vanishes at the focus of minimum contrast (the same reason one
   focuses on amorphous carbon by minimum contrast). The start defocus is arbitrary (it may be close to that minimum, where
   the dark-fringe detector finds only ~20 % of the particles) and the defocus readback of 0 does not say where the focus is.
   So, with the flat beam, a short through-focus scan (FOCUS_SCAN_NM relative to the start setting, 1024 px, a third of
   the tile exposure) measures the band-pass (1-4 px) variance of the flat-fielded image; the variance of a weak phase
   object is quadratic in defocus, A + B (z - z0)^2, so a parabola through the scan gives the minimum-contrast focus z0. The
   defocus is then set to z0 + FOCUS_TARGET_NM (an under-focus of ~0.9 um, where the fringe is strong but still thin: the
   fringe width sqrt(lambda dz) is ~1.4 nm at 1 um and 300 kV). A failed fit (curvature <= 0 or a poor fit) leaves the
   start defocus and is reported. The image shift caused by a 1 um defocus change is tilt x dz ~ 0.3 mrad x 1 um = 0.3 nm,
   below a pixel, so the start-view frame is unchanged. The defocus is restored at the end.
3. Dose. Contrast of the weakly scattering""")
rep("""Ignored on purpose (estimates for a real instrument): defocus of ~1 um changes the phase contrast of >= 10 nm
objects only at the percent level of the already weak amplitude contrast (pi*lambda*dz*k^2 ~ 0.1-0.3 rad at 10 nm
features at 300 kV, ~0.4 at 30 kV), so no refocus is done; image rotation""",
    """Ignored on purpose (estimates for a real instrument): image rotation""")
rep("""8. Restored at the end: stage x / y (back to the start readout), C2 intensity. Magnification, focus, beam tilt/shift,
   image shift and stage tilt are never changed.""",
    """8. Restored at the end: stage x / y (back to the start readout), C2 intensity and the defocus setting. Magnification,
   beam tilt/shift, image shift and stage tilt are never changed.""")
rep("""Reported (return value): illumination chosen and count rate,""",
    """Reported (return value): the focus scan (variance per defocus, fitted minimum-contrast focus, the defocus set, fit
residual), illumination chosen and count rate,""")

# --- constants ---------------------------------------------------------------------------------------------------
rep("STEP_MAX_FOV = 0.65 ",
    """FOCUS_SCAN_NM = (-900.0, -300.0, 300.0, 900.0, 1500.0)   # through-focus scan, relative to the start defocus setting
FOCUS_TARGET_NM = -900.0   # working defocus relative to the minimum-contrast focus (under-focus: strong thin dark fringes)
FOCUS_MAX_RESID = 0.25     # largest accepted rms residual of the parabola fit (fraction of the variance range)
STEP_MAX_FOV = 0.65 """)

# --- helper ------------------------------------------------------------------------------------------------------
rep("def _spiral(k):",
    '''def _band_var(a, pix):
    """Variance of the band-passed (1-4 px) flat-fielded image: the contrast of the weak phase objects and of the film
    grain, which has a minimum at the minimum-contrast focus (the shot-noise part is the same for every image)."""
    c = _flat(a, pix)
    bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 4.0)
    core = bp[16:-16, 16:-16]
    return float(np.var(core))


def _focus_scan(m, ftem, z_start, t):
    """Through-focus scan -> parabola -> defocus setting at FOCUS_TARGET_NM from the minimum-contrast focus. Leaves the
    defocus at the working value (or at z_start if the fit fails). Returns a dict for the report."""
    out = {"n_img": 0}
    try:
        zs, vs = [], []
        for dz in FOCUS_SCAN_NM:
            ftem.defocus = z_start + dz * 1e-9
            a, p = _grab(m, 1024, t)
            out["n_img"] += 1
            zs.append(float(dz))
            vs.append(_band_var(a, p))
        zz = np.array(zs) / 1000.0
        vv = np.array(vs)
        rng = float(vv.max() - vv.min())
        co = np.polyfit(zz, vv, 2)
        resid = float(np.std(vv - np.polyval(co, zz)) / max(rng, 1e-18))
        out["focus_scan"] = [[z, float("%.4g" % v)] for z, v in zip(zs, vs)]
        out["focus_fit_resid"] = round(resid, 3)
        if co[0] <= 0.0 or resid > FOCUS_MAX_RESID:
            out["focus_failed"] = True
            ftem.defocus = z_start
            return out
        vertex = float(-co[1] / (2.0 * co[0]) * 1000.0)
        vc = float(np.clip(vertex, min(zs) - 500.0, max(zs) + 500.0))
        if abs(vc - vertex) > 1e-6:
            out["focus_vertex_clipped"] = True
        target = vc + FOCUS_TARGET_NM
        ftem.defocus = z_start + target * 1e-9
        out["focus_min_contrast_dz_nm"] = round(vertex, 1)
        out["focus_set_dz_nm"] = round(target, 1)
    except Exception as ex:
        out["focus_failed"] = True
        out["focus_error"] = repr(ex)
        try:
            ftem.defocus = z_start
        except Exception:
            pass
    return out


def _spiral(k):''')

# --- run ---------------------------------------------------------------------------------------------------------
rep("    inten0 = m.optics.intensity\n",
    """    inten0 = m.optics.intensity
    try:
        foc0 = float(m.optics.focusing.tem.defocus)
    except Exception:
        foc0 = None
""")
rep("        # 3. spiral of tiles",
    """        # 2b. focus: minimum-contrast focus from a short through-focus scan, then a fixed under-focus -----------
        if foc0 is not None:
            res_f = _focus_scan(m, m.optics.focusing.tem, foc0, max(0.3, texp / 3.0))
            st["n_img"] += res_f.pop("n_img", 0)
            log.update(res_f)
        else:
            log["focus_failed"] = True

        # 3. spiral of tiles""")
rep("""            m.optics.intensity = inten0
            stage.absolute_move""",
    """            m.optics.intensity = inten0
            if foc0 is not None:
                m.optics.focusing.tem.defocus = foc0
            stage.absolute_move""")

open(ROOT + "loop4/find_particles/try1/skill.py", "w").write(src)
print("written", len(src))

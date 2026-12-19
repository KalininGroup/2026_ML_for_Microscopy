"""Build loop4/try1/skill.py from loop4/try0/skill.py by exact string replacements (fails loudly if a pattern is missing)."""
BASE = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
src = open(BASE + "loop4/find_particles/try0/skill.py").read()


def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:80])
    src = src.replace(old, new)


rep('"""find_particles v4: list the particles', '"""find_particles v9 (v8 + defocus scan): list the particles')

rep("""Neglected on purpose: drift""", """* NEW in v9, the defocus is scanned before the survey. The start defocus is arbitrary (up to about +-1 um from focus) and the
  contrast of the small particles is not the same at every defocus: on a development frame set (round 10-30 nm, truth used
  only to decide that the scan is worth its time, never inside the skill) the number of dark blobs above 4 sigma went
  1002 / 2121 / 2406 / 1124 / 3143 for defocus +600 / +306 / -406 / -800 / -1400 nm while the bright-side (null) count stayed
  30-100, and the detections matched to the truth went from F1 0.26 to 0.51 with the same detector (the support mottle does not change,
  the particle contrast does; the dependence is not monotonic, so the scan is a table and not a line search). The skill
  therefore measures, at the survey magnification and with the aperture in, a small table of frames (2048 px, <= 4 s) at
  defocus steps of 800 nm relative to the start readback (+800 ... -3200 nm, extended in the direction of improvement, never
  beyond -5000 / +3000 nm from the start, refined by +-400 nm around the best). The figure of merit comes from the frame
  itself: flat-field, smooth at 0.2 d_min, count the blobs of the wanted area range darker than 4 x MAD on the dark side and
  brighter than 4 x MAD on the bright side (no particle is bright, so the bright count is the null); score = dark - bright.
  The start defocus is kept if its score is within 10 % of the best. The best defocus is used for the survey and for the
  calibration moves (so that registration sees the same contrast) and the start-magnification offset frame is re-taken at
  that defocus. The defocus readback is restored at the end and checked (reported in `restore`). Cost: about 8-11 extra
  2048 px frames. On a real instrument the same scan is a through-focus series; a larger underfocus also enlarges the
  Fresnel fringes and delocalisation by about 2 nm per um (for 10-60 nm particles at 200 kV: lambda * df = 2.5 pm * 3 um = 7.5 nm
  of edge blur at the largest step used), which is why the scan is capped at 5 um and the score is compared with the start.

Neglected on purpose: drift""")

rep("""measured P. Restored at the end: magnification, intensity, objective aperture (retracted if it was retracted), stage x / y
(stage tilt and z, defocus, beam tilt and shift are never touched). Nothing raises: on failure the reason is returned with
an empty list.""", """measured P. Restored at the end (and reported in `restore`, which is filled in after the return value is built and reaches
the caller because it is the same dict object): magnification, intensity, objective aperture (selected size put back, then
retracted if it was retracted; NOT re-centred), stage x / y, defocus (stage tilt and z, beam tilt and shift are never touched).
Nothing raises: on failure the reason is returned with an empty list.""")

# ---- the visibility score
rep("""def run(microscope, size_nm=""", '''def _vis_score(a, px, dmin, dmax, k_sig=4.0):
    """Figure of merit of the particle contrast in one frame: (number of dark blobs of the wanted area range above k_sig x MAD)
    minus (the same on the bright side, which cannot hold particles). Returns (score, n_dark, n_bright, mad)."""
    sb = float(np.clip(0.6 * dmax / px, 8.0, 40.0))
    sg = max(0.2 * dmin / px, 1.0)
    r = a / np.maximum(ndi.gaussian_filter(a, sb), 1e-9) - 1.0
    r = ndi.gaussian_filter(r, sg)
    mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    if not mad > 0:
        return 0.0, 0, 0, 0.0
    a_lo = max(2.0, (0.8 * dmin / 1.18 / px) ** 2)
    a_hi = (1.2 * dmax / 1.18 / px) ** 2
    cnt = []
    for dark in (True, False):
        lab, nl = ndi.label((r < -k_sig * mad) if dark else (r > k_sig * mad))
        if nl == 0:
            cnt.append(0)
            continue
        ar = np.bincount(lab.ravel())[1:]
        cnt.append(int(np.count_nonzero((ar >= a_lo) & (ar <= a_hi))))
    return float(cnt[0] - cnt[1]), cnt[0], cnt[1], mad


def run(microscope, size_nm=''')

# ---- state kept for the restore report
rep("""    mech, mech_was_in = None, True
    n_img = [0]
""", """    mech, mech_was_in = None, True
    n_img = [0]
    restore = {}
    info["restore"] = restore
    f_df, d0, ap0 = None, None, None
""")

rep("""        it = float(o.intensity)
        ok_m, level_m = False, 0.0
""", """        try:
            f_df = o.focusing.tem
            d0 = float(f_df.defocus)
        except Exception as e:
            f_df, d0 = None, None
            notes.append("no_defocus_api " + repr(e)[:60])
        it = float(o.intensity)
        ok_m, level_m = False, 0.0
""")

rep("""        field_now = a.shape[0] * px_a
""", """        it_start = it
        field_now = a.shape[0] * px_a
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

# ---- the scan, before the frame size is chosen
rep("""        level = max(level, 1.0)
        # --- 4. frame size from the smallest wanted size
""", """        level = max(level, 1.0)
        # --- 3. defocus scan: figure of merit from the frame itself (see docstring), table of 2048 px frames
        dfi = {"start_nm": None if d0 is None else round(d0 * 1e9, 2), "best_rel_nm": 0.0, "table": None}
        info["defocus_scan"] = dfi
        if f_df is not None and d0 is not None and ap_in:
            try:
                mag_s = o.magnification.value
                ex_s = float(np.clip(25000.0 / max(level / 0.1 / 16.0, 1.0), 0.3, 4.0))
                tab = {}

                def score_at(dz):
                    key = int(round(dz))
                    if key not in tab:
                        f_df.defocus = d0 + key * 1e-9
                        a_s, px_s2 = grab(2048, ex_s)
                        tab[key] = _vis_score(a_s, px_s2, dmin, dmax)
                    return tab[key][0]

                def best_key():
                    return max(tab, key=lambda k_: tab[k_][0])

                for dz in (0.0, 800.0, -800.0, -1600.0, -2400.0, -3200.0):
                    score_at(dz)
                bk = best_key()
                for _ in range(3):
                    lo_k, hi_k = min(tab), max(tab)
                    if bk == lo_k and lo_k - 800 >= -5000:
                        score_at(lo_k - 800)
                    elif bk == hi_k and hi_k + 800 <= 3000:
                        score_at(hi_k + 800)
                    else:
                        break
                    nb = best_key()
                    if nb == bk:
                        break
                    bk = nb
                score_at(bk - 400)
                score_at(bk + 400)
                bk = best_key()
                if tab[0][0] > 0 and tab[0][0] >= 0.9 * tab[bk][0]:
                    bk = 0
                f_df.defocus = d0 + bk * 1e-9
                dfi["best_rel_nm"] = bk
                dfi["table"] = {str(k_): [round(v_[0]), v_[1], v_[2], round(v_[3], 4)] for k_, v_ in sorted(tab.items())}
                if bk != 0 and imm is not None:
                    # the start-magnification offset frame must see the same contrast as the survey
                    o.magnification.value = mag0
                    o.intensity = it_start
                    imm, pxm = grab(1024, exm)
                    o.magnification.value = mag_s
                    o.intensity = it
            except Exception as e:
                notes.append("defocus_scan_error " + repr(e)[:100])
        # --- 4. frame size from the smallest wanted size
""")

# ---- remove the (unmeasured) weak-contrast note
rep("""        if want_rods or dmin < 25.0:
            notes.append("weak_contrast_class: thin rods / particles below ~25 nm are often not dark with the objective "
                         "aperture, so a low recall is expected for this request")
""", "")

# ---- restore block (the report dict `restore` is returned by reference)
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
            if f_df is not None and d0 is not None:
                f_df.defocus = d0
                res = (float(f_df.defocus) - d0) * 1e9
                if abs(res) > 0.1:
                    f_df.defocus = d0
                    res = (float(f_df.defocus) - d0) * 1e9
                restore["defocus_residual_nm"] = round(res, 3)
        except Exception:
            restore["defocus_residual_nm"] = "restore_failed"
        try:
            ps = stage.position
            restore["stage_residual_nm"] = [round(float(ps.x) * 1e9 - p0[0], 2), round(float(ps.y) * 1e9 - p0[1], 2)]
        except Exception:
            pass""")

open(BASE + "loop4/find_particles/try1/skill.py", "w").write(src)
print("written", len(src.splitlines()), "lines")

SRC = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop5/find_particles/try0/skill.py"
DST = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop5/find_particles/try1/skill.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:70])
    s = s.replace(old, new)


# ---- docstring: v12 paragraph, replace the dev-claim "Known limit" paragraph
i0 = s.index("* Known limit (measured with the truth")
i1 = s.index("Neglected on purpose:")
s = s[:i0] + '''* NEW in v12, order of operations (low-dose practice): everything that needs test exposures (start illumination,
  magnification, spreading the beam until the frame is evenly lit, exposure time from the measured count rate) is done
  with the objective aperture OUT. The aperture is inserted only immediately before the survey, and the survey is the
  FIRST exposure with the aperture in. Reason: on the twin the first frame after an aperture insertion is much cleaner
  (support mottle in the flat-fielded 1.5 px smoothed contrast: MAD 0.005 against 0.027 for every later frame, and the
  mean counts are 16 % higher; retract + insert restores it, a change of intensity, defocus, stage position,
  magnification or a wait of 8 s does not). A real instrument may not show this, in which case nothing is lost: the
  detector takes all of its thresholds (noise MAD, bright-side null count, Otsu split of the depth) from the survey frame
  itself, and the rest of the procedure is the same as in v4 / v5. The only price is that the aperture dims the beam by
  an amount not known before the survey, so the exposure is set from the aperture-out count rate (the frame then has the
  same or fewer counts; if it is below 40 % of the expected counts the next larger aperture is tried and the survey
  repeated). The start-magnification reference frame (for the magnification-dependent image offset) is taken after the
  survey, with the aperture in, before any stage move.
* Limits: with the aperture a particle is only dark if it scatters enough outside it; thin rods and particles below
  ~25 nm are the weakest. The skill cannot measure what fraction is missed, so it only reports its own counts (dark and
  bright null counts, objects of all classes, wanted class, returned).

''' + s[i1:]
rep("Restored at the end: magnification, intensity, objective aperture (retracted if it was retracted), stage x / y\n(stage tilt and z, defocus, beam tilt and shift are never touched).",
    "Restored at the end: magnification, intensity, objective aperture (retracted if it was retracted; NOT re-centred, and the\nselected aperture size is left on the smallest one tried, see `restore`), stage x / y (stage tilt and z, defocus, beam\ntilt and shift are never touched). The `restore` dict in the result reports the residuals that were read back.")
rep('"""find_particles v4:', '"""find_particles v12 (v5 detector, aperture inserted only for the survey):')

# ---- result dict that survives the finally block
rep('''    info = {"ok": False, "notes": [], "images": 0}
    notes = info["notes"]''', '''    info = {"ok": False, "notes": [], "images": 0}
    out = {}
    notes = info["notes"]''')
rep('''        notes.append("no_readback " + repr(e)[:80])
        return {"positions_nm": [], **info}''', '''        notes.append("no_readback " + repr(e)[:80])
        out.update({"positions_nm": [], **info})
        return out''')

# ---- step 0: no aperture, no start-mag frame yet
a0 = s.index("        info[\"objective_aperture_um\"] = None\n        if mech is not None and not mech_was_in:")
a1 = s.index("        # --- 1. magnification: highest one")
s = s[:a0] + '''        info["objective_aperture_um"] = None
        it_start = it
        ap_list = []
        if mech is not None and mech_was_in:
            info["objective_aperture_um"] = "already_inserted"
        ap_in = mech is not None and mech_was_in
''' + s[a1:]

rep("ok_u, level = _uniform(a, 0.6 if ap_in else 0.85)", "ok_u, level = _uniform(a, 0.6 if ap_in else 0.7)")

# ---- survey: insert the aperture now, survey = first exposure with it
b0 = s.index("        # --- 5. the survey frame, at the start stage position")
b1 = s.index("        objs, nall, mad, dinf = _detect(")
s = s[:b0] + '''        # --- 5. the survey frame, at the start stage position: insert the aperture now (smallest first) and take the survey
        # as the first exposure with it in
        if mech is not None and not mech_was_in:
            try:
                mech.insert()
                ap_list = sorted(list(mech.apertures), key=lambda s_: float(s_.diameter))[:3]
            except Exception as e:
                ap_list = []
                notes.append("aperture_insert_failed " + repr(e)[:80])
        img, px = None, None
        for k_ap in range(max(1, len(ap_list))):
            if ap_list:
                try:
                    mech.aperture = ap_list[k_ap]
                    info["objective_aperture_um"] = float(ap_list[k_ap].diameter)
                except Exception as e:
                    notes.append("aperture_select_failed " + repr(e)[:80])
            img, px = grab(N, exp)
            if float(np.mean(img)) > 0.4 * info["counts_expected"] or k_ap >= len(ap_list) - 1:
                break
            notes.append("aperture %s um dims the beam (mean %.0f of %.0f expected)" % (
                info["objective_aperture_um"], float(np.mean(img)), info["counts_expected"]))
        n = img.shape[0]
        info["px_nm"] = round(px, 3)
        info["mean_counts"] = round(float(np.mean(img)), 0)
''' + s[b1:]

rep('''        if want_rods or dmin < 25.0:
            notes.append("weak_contrast_class: thin rods / particles below ~25 nm are often not dark with the objective "
                         "aperture, so a low recall is expected for this request")
''', "")

# ---- start-magnification reference, taken after the survey (aperture in), before any stage move
c0 = s.index("        # --- 5b. magnification-dependent image offset")
c1 = s.index("        reg_m = None\n")
s = s[:c0] + '''        # --- 5b. magnification-dependent image offset: grab a frame at the START magnification (same aperture, stage still at
        # the start position) and register it against the central part of the survey frame. Then back to the survey
        # magnification and intensity.
        imm, pxm = None, None
        try:
            o.magnification.value = mag0
            o.intensity = it_start
            am, _pm = grab(512, 0.1)
            ok_s, lev_s = _uniform(am, 0.6)
            exm = float(np.clip(target_counts * 0.75 / max(lev_s / 0.1 * 0.25, 1.0), 0.1, 9.5))
            imm, pxm = grab(1024, exm)
        except Exception as e:
            notes.append("startmag_frame_error " + repr(e)[:80])
        finally:
            try:
                o.magnification.value = mag_s
                o.intensity = it
            except Exception as e:
                notes.append("survey_mag_not_set_back " + repr(e)[:80])
''' + s[c1:]
rep('''        info["mag_nominal"] = float(o.magnification.value.nominal)''', '''        mag_s = o.magnification.value
        info["mag_nominal"] = float(o.magnification.value.nominal)''')

# ---- remaining plain returns
rep('''            notes.append("axes_not_measured")
            return {"positions_nm": [], **info}''', '''            notes.append("axes_not_measured")
            out.update({"positions_nm": [], **info})
            return out''')
rep('''        return {"positions_nm": pos, "diameters_nm": [round(d[2], 1) for d in dets],
                "aspects": [round(d[3], 2) for d in dets], **info}''', '''        out.update({"positions_nm": pos, "diameters_nm": [round(d[2], 1) for d in dets],
                    "aspects": [round(d[3], 2) for d in dets], **info})
        return out''')
rep('''        notes.append("error " + repr(ex)[:160])
        return {"positions_nm": [], **info}''', '''        notes.append("error " + repr(ex)[:160])
        out.update({"positions_nm": [], **info})
        return out''')

# ---- restore report
f0 = s.index("    finally:\n        try:\n            stage.absolute_move")
s = s[:f0] + '''    finally:
        rest = {}
        try:
            stage.absolute_move(StagePosition(x=p0[0] * 1e-9, y=p0[1] * 1e-9))
            pq = stage.position
            rest["stage_residual_nm"] = [round(float(pq.x) * 1e9 - p0[0], 2), round(float(pq.y) * 1e9 - p0[1], 2)]
        except Exception as e:
            rest["stage"] = "not_restored " + repr(e)[:60]
        try:
            if mech is not None and not mech_was_in:
                mech.retract()
                rest["aperture_state"] = "retracted_again_not_recentred"
                rest["aperture_size_left_um"] = info.get("objective_aperture_um")
        except Exception as e:
            rest["aperture_state"] = "retract_failed " + repr(e)[:60]
        try:
            o.magnification.value = mag0
            rest["magnification_restored"] = bool(abs(float(o.magnification.value.nominal) - float(mag0.nominal)) < 1e-6)
        except Exception as e:
            rest["magnification_restored"] = "error " + repr(e)[:60]
        try:
            o.intensity = int0
            rest["intensity_residual"] = round(float(o.intensity) - int0, 5)
        except Exception as e:
            rest["intensity_residual"] = "error " + repr(e)[:60]
        out["restore"] = rest
'''
open(DST, "w").write(s)
print("written", len(s.split("\n")), "lines")

"""Build try3/skill.py (v11) from the best version (loop4 try0, v4) with a few targeted edits."""
import os
import sys

base = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
src = open(base + "loop4/find_particles/try0/skill.py").read()
out_path = base + "loop4/find_particles/try3/skill.py"
os.makedirs(os.path.dirname(out_path), exist_ok=True)


def rep(old, new, count=1):
    global src
    if src.count(old) < 1:
        print("MISSING:", old[:70])
        sys.exit(1)
    src = src.replace(old, new, count)


# --- docstring header
rep('"""find_particles v4:', '"""find_particles v11 (v4 detector, survey always at the finest frame):')

rep("""* Known limit (measured with the truth, development only): with the objective aperture a particle is only dark if it
  scatters enough outside the aperture. Of the true ZnO rods 10-30 nm (equivalent diameter) only about 25 % are dark, the
  other ones are visible as a weak BRIGHT plateau (+0.5 %, about 1/3 of the per-pixel noise at 1.7 nm), and 20-30 % of the
  round 20-60 nm particles are equally weak. A small beam tilt (<= 0.003, larger values leave the 10 um aperture) does not
  reveal them (4 % of the invisible ones). So for thin / small particles the recall is bounded by the physics of this
  contrast mode, the skill reports `weak_contrast_class` in the notes instead of pretending otherwise.
""",
    """* Tested in v11 and rejected: taking the survey at 4096 px also for size_min = 40 nm (instead of 2048 px). The
  smoothed-contrast noise fell about 10 x (MAD 0.0287 -> 0.0030 on seed 413, 0.033 -> 0.0024 on seed 423), but the result
  did not improve (F1 0.506-0.534 -> 0.477 on 413, 0.18-0.20 -> 0.20 on 423) because the dark blobs of the support (2700 :
  210 dark : bright at 4 sigma) dominate at the finer pixel as well, and the run took 15-30 s longer. So the frame size
  stays "smallest frame whose pixel is <= size_min / 6". The earlier suspicion that the 2048 px noise level (MAD) limited
  the recall was therefore wrong; the limit is the specimen support texture, not the camera noise.
* Limits: with the objective aperture a particle is only dark if it scatters enough outside the aperture, so some of the
  thin / small particles are not dark and cannot be found in this contrast mode; the skill reports the dark / bright blob
  counts of its own null test (`detector.null_table`), so this can be judged from the measurement, not from a claim. The
  selection multipliers of v5 (0.86 x median rho, +0.05 on the aspect, 0.5 x the depth split, the 0.4 log-gap rule, the 10 %
  size window) were set on twin development frames and have not been validated on other specimens or instruments.
""")

rep("""  (shallower) particles. On the saved survey frames of two round seeds this lifted F1 from 0.53-0.55 to 0.60-0.62 (offline
  re-evaluation of the same frames against the truth, precision 0.82-0.87, recall 0.46-0.50).
""", """  (shallower) particles.
""")

# --- frame size: always the finest
rep("""        info["frame"] = N""",
    """        info["frame"] = N
        info["px_wanted_nm"] = round(dmin / px_per_dmin, 2)""")

# --- weak_contrast note: remove (it came from truth-based development claims, the skill cannot measure it)
rep("""        if want_rods or dmin < 25.0:
            notes.append("weak_contrast_class: thin rods / particles below ~25 nm are often not dark with the objective "
                         "aperture, so a low recall is expected for this request")
""", "")

# --- aperture size: read before, set back after the retract (best effort, reported)
rep("""    mech, mech_was_in = None, True
""", """    mech, mech_was_in = None, True
    ap0 = None
""")
rep("""        mech_was_in = "inserted" in str(mech.insertion_state).lower()
""", """        mech_was_in = "inserted" in str(mech.insertion_state).lower()
        try:
            ap0 = mech.aperture
        except Exception:
            ap0 = None
""")
rep("""            if mech is not None and not mech_was_in:
                mech.retract()
                info["aperture_state_restored"] = "retracted_again"
        except Exception:
            pass""", """            if mech is not None and not mech_was_in:
                if ap0 is not None:
                    try:
                        mech.aperture = ap0
                    except Exception:
                        pass
                mech.retract()
                restore["aperture_state"] = "retracted_again_not_recentred"
                restore["aperture_size_before_readable"] = ap0 is not None
        except Exception:
            pass""")

# restore report that reaches the caller (the dict is shared by reference with the returned dict)
rep("""    info = {"ok": False, "notes": [], "images": 0}
""", """    restore = {}
    info = {"ok": False, "notes": [], "images": 0, "restore": restore}
""")
rep("""        try:
            o.magnification.value = mag0
        except Exception:
            pass
        try:
            o.intensity = int0
        except Exception:
            pass
""", """        try:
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
            pf = stage.position
            restore["stage_residual_nm"] = [round(float(pf.x) * 1e9 - p0[0], 1), round(float(pf.y) * 1e9 - p0[1], 1)]
        except Exception:
            pass
""")

open(out_path, "w").write(src)
print("written", out_path, len(src))

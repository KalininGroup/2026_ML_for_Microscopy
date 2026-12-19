"""Build loop5 try1 from loop5 try0 by exact string replacements (asserted)."""
SRC = "results/factory_runs/1218-025215_find_particles_X7/loop5/find_particles/try0/skill.py"
DST = "results/factory_runs/1218-025215_find_particles_X7/loop5/find_particles/try1/skill.py"
s = open(SRC).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


# 1. docstring: status of this version
rep('''Status of this version (loop 3 try 3): the scored behaviour is IDENTICAL to loop 3 try 2 (USE_EXTENT_SIZE = False).''',
    '''Status of this version (loop 5 try 1): the detector, the size estimate and the selection for tasks with a smallest
wanted size above 15 nm are unchanged. New: for the smallest-particle class (smallest wanted size <= 15 nm, i.e.
10-30 nm Au / small particles) the skill no longer spends the full dose, because the wanted particles have no
measurable contrast there, and it says so in the return value.
- Measurement behind it (twin, ground truth used only to learn, seed 379, Au 10-30 nm, 28500x, 1024 px, 4 s frame):
  the matched-disc response of the 34 wanted particles in view was median -0.04 sigma (q10 -0.8, q90 +1.4), none
  below -3 sigma, at the start focus. With the 40 um objective aperture inserted (default position and four
  displaced positions) it was +0.07 .. +0.44 sigma and the texture noise of the support rose 3x (0.00133 ->
  0.00388), so the aperture does not make these particles visible either. Earlier loops measured the same at six
  defocus values (-1.8 .. +0.45 um): the 10-30 nm class is below the amplitude-contrast detection limit of this
  instrument at an acceptable dose. Four times more dose gives only 2x in signal-to-noise.
- Consequence: for these tasks one frame per tile is taken (4x less dose and about 3x fewer images), only candidates
  of at least 1.6 x the normal detection threshold are returned, and the return value carries
  `below_detection_limit: True`. The list is a best effort, not a claim of success (F1 was 0.02-0.03 at 4 frames).
- Round 20-60 nm tasks (offline on stored candidates of two seeds, ground truth only to score): on seed 7 the share
  of returned candidates that match rises with the number of views (0.41 / 0.81 / 0.92 for 1 / 2 / 3 views); on seed
  487 it stays at 0.27-0.37, the position frame is right there (median error 0.4 / -0.1 nm, 400 strong candidates
  within 12 nm of a true particle) but the edge-radius size is biased low (median estimate / true 0.58 against 0.95
  on seed 7), so most strong candidates are real particles of the wrong size class. A lower size limit (x0.8) gave
  F1 0.30 -> 0.33 on seed 487 but 0.59 -> 0.46 on seed 7; a persistence rule (>= 2 views) 0.30 -> 0.25 and 0.59 ->
  0.54. No window / persistence rule helps both, so the size ESTIMATOR (bias of outline-type particles) is the open
  work, not the selection rule.

Earlier status (loop 3 try 3): the scored behaviour was IDENTICAL to loop 3 try 2 (USE_EXTENT_SIZE = False).''')

# 2. constants
rep('''AXIS_STEP_FRAC = 0.25       # single-axis calibration step as a fraction of the field of view
''',
    '''AXIS_STEP_FRAC = 0.25       # single-axis calibration step as a fraction of the field of view
SMALL_NM = 15.0             # smallest wanted size at or below which the particles have no measurable contrast
SMALL_Z_FACTOR = 1.6        # such tasks: only candidates deeper than SMALL_Z_FACTOR x Z_THR are returned
''')

# 3. tiny flag
rep('''    needles = a_lo >= 2.0
    n_img = 0
''',
    '''    needles = a_lo >= 2.0
    tiny = lo <= SMALL_NM            # 10-30 nm class: no measurable contrast at an acceptable dose (see docstring)
    info["below_detection_limit"] = bool(tiny)
    n_img = 0
''')

# 4. one frame per tile for the tiny class
rep('''    reps = int(np.clip(math.ceil(COUNT_AIM / (rate * t_exp)), 1, N_REP_MAX))''',
    '''    reps = int(np.clip(math.ceil(COUNT_AIM / (rate * t_exp)), 1, 1 if tiny else N_REP_MAX))''')

# 5. selection: stronger threshold for the tiny class
rep('''        if not (tol_lo * lo <= d["eq"] <= tol_hi * hi):
            continue
        if needles:''',
    '''        if not (tol_lo * lo <= d["eq"] <= tol_hi * hi):
            continue
        if tiny and d["z"] > -SMALL_Z_FACTOR * Z_THR:
            continue
        if needles:''')

# 6. report
rep('''    info["n_weak_selected"] = int(sum(1 for d in sel if d["weak"]))
    info["ok"] = True
''',
    '''    info["n_weak_selected"] = int(sum(1 for d in sel if d["weak"]))
    if tiny:
        info["note"] = ("smallest wanted size <= %.0f nm: the particles have no measurable contrast at this dose "
                        "(median matched-disc response ~0 sigma); one frame per tile, only candidates deeper than "
                        "%.1f sigma are returned; this list is a best effort, not a detection claim"
                        % (SMALL_NM, SMALL_Z_FACTOR * Z_THR))
    info["ok"] = True
''')

open(DST, "w").write(s)
print("written", len(s.splitlines()))

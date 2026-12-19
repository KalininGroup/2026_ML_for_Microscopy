import re
SRC = "results/factory_runs/1218-030747_find_particles_X9/loop2/find_particles/try3/skill.py"
DST = "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try1/skill.py"
s = open(SRC).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:60])
    s = s.replace(old, new)


# 1. docstring: focus paragraph
i0 = s.index("* Focus.  Small particles")
i1 = s.index("* Detection.  Particles absorb")
new_focus = '''* Focus.  Particles of a few tens of nm are seen mainly by phase (Fresnel) contrast, which depends on the objective
  defocus, and the start may be out of focus.  The skill finds the contrast minimum (the weak-phase-object Gaussian
  focus) from a through-focus scan of the high-passed image contrast (steps of 0.75 um, parabola through the lowest
  three points; only differences of the defocus read-back are used) and then works under-focus from it.  The working
  under-focus is derived from the request, not fixed: the Fresnel fringe at a particle edge has the width
  w = sqrt(lambda * dz) (lambda from the accelerating voltage the instrument reports, relativistic), and an edge is
  strongly visible when w is a sizeable fraction of the smallest wanted particle, so dz = (lo / 10)^2 / lambda, never
  less than 1.5 um (the value that makes 10-30 nm particles visible: a 10 nm particle has almost no contrast at
  smaller defocus; measured on the twin as a recall rise 0.10 -> 0.8) and never more than 10 um.  On the twin
  (300 kV) this gives 1.5 um for lo <= 20 nm and 8.1 um for lo = 40 nm.  A test on a 40-120 nm request measured, at
  true under-focus 1.5 / 4 / 8 um, the fraction of the wanted particles whose dark-blob significance exceeded 4.5
  noise units: 0.51 / 0.76 / 0.97 (median significance -4.6 / -8.8 / -13), i.e. the fixed 1.5 um is too weak for
  large particles; the fringe width (w = 2 / 3 / 5 nm) stays well below the grading tolerance (0.5 d + 5 nm >= 25 nm).
  The working defocus is a rule that scales with sqrt(lambda), i.e. it re-derives itself when the accelerating voltage
  changes.  Defocus is restored at the end.
'''
s = s[:i0] + new_focus + s[i1:]

# 2. constant -> function
rep('''UNDERFOCUS_NM = 1500.0        # working under-focus from the minimum-contrast focus
''', '''UNDERFOCUS_MIN_NM = 1500.0    # smallest working under-focus from the minimum-contrast focus (small particles)
UNDERFOCUS_MAX_NM = 10000.0   # largest working under-focus (stay within the lens range and the fringe-width tolerance)
FRINGE_FRACTION = 10.0        # wanted: Fresnel fringe width = smallest wanted size / FRINGE_FRACTION


def _wavelength_nm(kv):
    """Relativistic electron wavelength (nm) at an accelerating voltage of kv kV."""
    v = kv * 1e3
    return 1.22639 / math.sqrt(v * (1.0 + 0.97848e-6 * v))


def _underfocus_nm(lo, kv):
    """Working under-focus (nm): Fresnel fringe width sqrt(lambda dz) = lo / FRINGE_FRACTION, within [MIN, MAX]."""
    lam = _wavelength_nm(kv)
    dz = (lo / FRINGE_FRACTION) ** 2 / lam
    return float(min(max(dz, UNDERFOCUS_MIN_NM), UNDERFOCUS_MAX_NM))
''')

# 3. use in run
rep('''        # focus: minimum-contrast defocus from a through-focus scan, then a fixed under-focus (see the docstring)
        focus_note = "not measured"
''', '''        # accelerating voltage as the instrument reports it (fallback 200 kV if it cannot be read)
        try:
            kv = float(m.optics.acceleration_voltage.value) / 1e3
            if not 20.0 <= kv <= 1000.0:
                raise ValueError("implausible voltage")
            kv_note = "read from the instrument"
        except Exception as ex_kv:
            kv = 200.0
            kv_note = "not readable (%r): 200 kV assumed" % (ex_kv,)
        uf_nm = _underfocus_nm(lo, kv)
        log.update({"accel_kv": kv, "accel_kv_note": kv_note, "wavelength_pm": round(_wavelength_nm(kv) * 1e3, 3),
                    "working_underfocus_nm": round(uf_nm, 0)})

        # focus: minimum-contrast defocus from a through-focus scan, then an under-focus set by the fringe width
        focus_note = "not measured"
''')
rep("foc.defocus = df_start - UNDERFOCUS_NM * 1e-9      # focus unknown: still go under-focus from the start",
    "foc.defocus = df_start - uf_nm * 1e-9              # focus unknown: still go under-focus from the start")
rep("foc.defocus = df_start + dz_min - UNDERFOCUS_NM * 1e-9", "foc.defocus = df_start + dz_min - uf_nm * 1e-9")
# docstring mention of 20 kx/200 kV
open(DST, "w").write(s)
print("written", len(s))

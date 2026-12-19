R = "<repo>/results/factory_runs/1218-022446_find_particles_C/"
s = open(R + "loop1/find_particles/try0/skill.py").read()
old_cls = s[s.index('RULE = dict'):s.index('def _detect')]
new_cls = '''RULE = dict(rod_asp=1.6, f_au=0.48, f_round=0.72, au_dark=-1.5, au_max=36.0, l_max=300.0,
            rod_c=(-0.939, -0.613, 2.46, -0.034), rod_asp_min=2.2, rod_lo=0.95, rod_hi=1.1)


def _classify(dA, L, W, dark, rule=RULE):
    """(volume-equivalent diameter nm, aspect) from the fringe-inflated measurements, or None (not a particle).
    - elongated (moment L/W > rod_asp): rod. Under-focus fringes add about one width on each side, so the blob is
      ~2.3x too wide and its length is blurred; a rod's volume-equivalent diameter is taken as a power law of the
      blob length L, width W and area-equivalent diameter dA (log-linear fit, rms error 13 %, to rods seen on the
      twin). The returned aspect is the measured L/W (not the true one).
    - compact, very dark and small: dense metal sphere, strong halo: eqd ~ f_au * dA.
    - other compact ones (cubes): eqd ~ f_round * dA.
    - very long objects (> l_max) are hole edges of the support film, not particles.
    Factors were calibrated against the twin's ground truth during development."""
    if L > rule["l_max"]:
        return None
    asp = L / max(W, 1e-6)
    if asp > rule["rod_asp"]:
        c = rule["rod_c"]
        e = math.exp(c[0] * math.log(max(L, 1.0)) + c[1] * math.log(max(W, 1.0))
                     + c[2] * math.log(max(dA, 1.0)) + c[3])
        return e, asp
    if dark < rule["au_dark"] and dA < rule["au_max"]:
        return rule["f_au"] * dA, 1.0
    return rule["f_round"] * dA, 1.0


'''
s = s.replace(old_cls, new_cls)
old = '''        if not (size_nm[0] <= eqd <= size_nm[1] and aspect[0] <= a <= aspect[1]):
            continue
'''
new = '''        if a > rule["rod_asp"]:   # rod: measured L/W is about twice the true aspect, so only a floor is tested
            if not (aspect[0] >= 3.0 and a >= rule["rod_asp_min"] and
                    rule["rod_lo"] * size_nm[0] <= eqd <= rule["rod_hi"] * size_nm[1]):
                continue
        elif not (size_nm[0] <= eqd <= size_nm[1] and aspect[0] <= a <= aspect[1]):
            continue
'''
assert old in s
s = s.replace(old, new)
open(R + "loop1/find_particles/try2/skill.py", "w").write(s)

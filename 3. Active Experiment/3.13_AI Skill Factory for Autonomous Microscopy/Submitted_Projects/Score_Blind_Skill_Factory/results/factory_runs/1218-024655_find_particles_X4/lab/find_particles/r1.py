"""build try2/skill.py from try1/skill.py with a small, explicit set of replacements."""
import os
base = "results/factory_runs/1218-024655_find_particles_X4/"
src = open(base + "loop2/find_particles/try1/skill.py").read()


def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:60])
    return s.replace(old, new)


s = src
s = rep(s, "arbitrary (0 at the start, true focus unknown), therefore",
        "arbitrary on a real instrument (its zero says nothing about true focus), therefore")
s = rep(s, "NECK_H_PX above the saddle between them (h-maxima)",
        "NECK_H_PX above the saddle between them (h-maxima)")
s = rep(s, """of the isolated ones, which is what this step targets. NECK_H_PX is one pixel-scale parameter (about 1.5 px = 4 nm,
  i.e. the blur of the edge), not a fitted size; the number of cut blobs is reported.""",
        """of the isolated ones, which is what this step targets. NECK_H_PX is one pixel-scale parameter (0.7 px = 2 nm, below
  the 1 px quantisation of the mask edge), not a fitted size; the number of cut blobs is reported. It was lowered from
  1.5 px after an offline comparison of 1.5 / 1.0 / 0.7 px on saved tiles of three seeds (two classes of rods): F1 rose
  or stayed equal at every step (0.40 -> 0.44, 0.45 -> 0.455, 0.65 -> 0.67), the number of cut blobs went from about
  120 to about 325 per run. A lower value risks cutting a rod at a pixel-noise dent; the solidity gate below and the
  duplicate merge limit that.""")
s = rep(s, "RULE = dict(rod_asp=1.6, f_au=0.48, f_round=0.72, au_dark=-1.5, au_max=36.0, f_rodk=0.9, l_max=300.0)",
        "RULE = dict(rod_asp=1.6, f_au=0.48, f_round=0.72, au_dark=-1.5, au_max=36.0, f_rodk=0.9, l_max=600.0)")
s = rep(s, "_N_NONCONVEX = [0]    # elongated candidates dropped because they are not convex\n",
        "_N_NONCONVEX = [0]    # elongated candidates dropped because they are not convex\n_N_TOOLONG = [0]      # objects dropped because they are longer than l_max (hole edges of the support film)\n")
s = rep(s, """    if L > rule["l_max"]:
        return None
""", """    if L > rule["l_max"]:
        _N_TOOLONG[0] += 1
        return None
""")
s = rep(s, "NECK_H_PX = 1.5       # a bulb must rise this many px (distance transform) above the neck to be a separate particle",
        "NECK_H_PX = 0.7       # a bulb must rise this many px (distance transform) above the neck to be a separate particle")
s = rep(s, "    _N_NONCONVEX[0] = 0\n    p0 =m.specimen.stage.position",
        "    _N_NONCONVEX[0] = 0\n    _N_TOOLONG[0] = 0\n    p0 = m.specimen.stage.position")
s = rep(s, '    res["n_rejected_nonconvex"] = _N_NONCONVEX[0]\n',
        '    res["n_rejected_nonconvex"] = _N_NONCONVEX[0]\n    res["n_rejected_too_long"] = _N_TOOLONG[0]\n    res["l_max_nm"] = RULE["l_max"]\n    res["rod_asp_moment"] = RULE["rod_asp"]\n')
s = rep(s, "- very long objects (> l_max) are hole edges of the support film, not particles.",
        "- very long objects (> l_max = 600 nm of measured length; the count is reported) are hole edges of the support film,\n      not particles. A true rod of 120 nm width-equivalent and aspect 5 is only about 170 nm long, so 600 nm leaves room.")
os.makedirs(base + "loop2/find_particles/try2", exist_ok=True)
open(base + "loop2/find_particles/try2/skill.py", "w").write(s)
print("written", len(s))

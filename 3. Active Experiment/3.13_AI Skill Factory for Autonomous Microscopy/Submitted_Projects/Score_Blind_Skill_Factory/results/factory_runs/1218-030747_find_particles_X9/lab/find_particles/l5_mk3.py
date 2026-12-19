import os
SRC = "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try2/skill.py"
DST = "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try3/skill.py"
s = open(SRC).read()

old1 = """                # a rod is thresholded at the detection level k (above half of its depth for weak ones) and its
                # width is only 1-3 pixels, so its area-derived diameter is under-estimated: the lower limit is
                # relaxed by a fixed margin (0.7), a judgement value that is not a measured quantity
                lo_eff = 0.7 * lo
"""
new1 = """                # the same lower limit as for the other classes: the wanted minimum itself (no relaxed margin).  A
                # relaxed margin (0.7 x lo) admitted many unwanted thinner / shorter rods and edge segments, which are
                # far more numerous than wanted ones just below the limit (see the docstring)
                lo_eff = lo
"""
assert old1 in s
s = s.replace(old1, new1)

old2 = """* Duplicates between overlapping tiles are removed"""
new2 = """* Rod lower limit.  An area-derived rod diameter d_eq = (1.5 w^2 L)^(1/3) is accepted from the wanted minimum lo
  upwards, like the other classes (an earlier version relaxed it to 0.7 lo for the 1-3 px width of a rod; that margin was a
  judgement value, not a measured quantity).  Re-running the detection offline on the 12 stored tiles of a 10-30 nm
  rod request (truth used only to read the result) the measured diameters of the wanted rods lie at 1.4-2.2 x lo
  (10-90 % range), while the unwanted returns pile up below lo (25 % of them below 0.95 lo): a cut at lo removed 47 of
  419 returns and only 3 true ones (F1 0.55 -> 0.59), because thin short dark segments are far more numerous than
  wanted rods just below the limit.  The wanted rods of a 20-60 nm request are not stored, so there the cut at lo is
  not checked offline.
* Duplicates between overlapping tiles are removed"""
assert old2 in s
s = s.replace(old2, new2, 1)

old3 = "and rods when the measured elongation exceeds 0.8 x the wanted minimum aspect (measurement blur lowers the\n  apparent elongation of short rods)."
assert old3 in s
os.makedirs(os.path.dirname(DST), exist_ok=True)
open(DST, "w").write(s)
print("written", len(s))

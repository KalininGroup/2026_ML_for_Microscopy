base = "results/factory_runs/1218-022506_find_particles_D/loop1/find_particles/"
s = open(base + "try1/skill.py").read()
s = s.replace('f_round=0.72', 'f_round=0.78')
a = '        if not (size_nm[0] <= eqd <= size_nm[1] and aspect[0] <= a <= aspect[1]):'
assert a in s
s = s.replace(a, '        if not (size_nm[0] * SIZE_LO_TOL <= eqd <= size_nm[1] * SIZE_HI_TOL and aspect[0] * ASP_LO_TOL <= a <= aspect[1]):')
b = 'K_EDGE = 2.4'
assert b in s
s = s.replace(b, '''# Acceptance tolerances: the fringe-inflated area gives a volume-equivalent diameter that scatters by about +-10 %
# (orientation of cubes, fringe overlap), so the window edges are softened by that spread. Rods measured a little
# below the requested aspect are accepted by the same argument (blurred widths).
SIZE_LO_TOL = 0.87
SIZE_HI_TOL = 1.1
ASP_LO_TOL = 0.85
K_EDGE = 2.4''', 1)
open(base + "try2/skill.py", "w").write(s)

"""lab copy m6_y.py: hollow compact bodies lose HOLLOW_K x t (default 2 = baseline) (development only)"""
s = open('results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/m6_x.py').read()
s = s.replace("DEV_SIG = 1.0\n", "DEV_SIG = 1.0\nHOLLOW_K = 2.0\nHOLLOW_TB = 0.0\n", 1)
s = s.replace("def _classify(dA, L, W, dark, t_nm, measured, pxn):", "def _classify(dA, L, W, dark, t_nm, measured, pxn, ring=0.0, tb=0.0):")
s = s.replace("    d2 = max(dA - t, 2.0)\n", "    if measured and ring >= RING_MIN_FRAC:\n        tt = tb if HOLLOW_TB > 0 else t_nm\n        tt = min(max(tt, 0.5 * t_nm), 1.5 * t_nm)\n        t = HOLLOW_K * tt\n    d2 = max(dA - t, 2.0)\n")
s = s.replace("ca = _classify(d[3], d[4], d[5], d[6], t_pop if measured else 0.0, measured, pxn)", "ca = _classify(d[3], d[4], d[5], d[6], t_pop if measured else 0.0, measured, pxn, d[8], d[7])")
open('results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/m6_y.py', 'w').write(s)
print('HOLLOW_K' in s, 'd[8], d[7]' in s)

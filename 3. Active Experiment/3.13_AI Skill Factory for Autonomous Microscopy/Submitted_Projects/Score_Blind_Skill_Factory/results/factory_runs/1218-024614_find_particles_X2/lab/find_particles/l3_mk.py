"""make lab variants: l3_v1.py (T_FACTOR parameter) and l3_sweep.py (comma-separated parameter sweeps)"""
b = 'results/factory_runs/1218-024614_find_particles_X2/'
s = open(b + 'loop3/find_particles/try1/skill.py').read()
s = s.replace('t = 2.0 * t_nm if measured else 0.0', 't = T_FACTOR * t_nm if measured else 0.0')
s = s.replace('K_SIGMA = 3.0 ', 'T_FACTOR = 2.0\nK_SIGMA = 3.0 ', 1)
open(b + 'lab/find_particles/l3_v1.py', 'w').write(s)
e = open(b + 'lab/find_particles/l3_eval.py').read()
e = e.replace('''for a in sys.argv[2:]:
    k, v = a.split('='); setattr(mod, k, float(v))''', '''import itertools
SW = []
for a in sys.argv[2:]:
    k, v = a.split('='); SW.append((k, [float(x) for x in v.split(',')]))''')
head, rest = e.split('allf = []', 1)
body = 'allf = []' + rest
body = ''.join('    ' + l + '\n' for l in body.splitlines())
new = head + '''for combo in itertools.product(*[[(k, x) for x in xs] for k, xs in SW]):
    for k, x in combo:
        setattr(mod, k, x)
    print('=== ', combo)
''' + body
open(b + 'lab/find_particles/l3_sweep.py', 'w').write(new)

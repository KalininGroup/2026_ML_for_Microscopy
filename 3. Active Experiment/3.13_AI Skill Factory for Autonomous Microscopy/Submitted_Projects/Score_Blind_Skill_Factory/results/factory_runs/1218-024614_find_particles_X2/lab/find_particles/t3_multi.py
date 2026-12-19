"""run t3_ratio variants in parallel processes. usage: t3_multi.py skill.py "K=V K2=V2" "K=V" ..."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
skill = sys.argv[1]
variants = sys.argv[2:]
base = '.venv/bin/python results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/t3_ratio.py'.split()


def run(v):
    cmd = base + [skill, '273', '189'] + v.split()
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=250)
    return v, out.stdout + out.stderr[-500:]


with ThreadPoolExecutor(4) as ex:
    for v, o in ex.map(run, variants):
        print('=== variant:', v or 'default')
        print('\n'.join(l for l in o.splitlines() if any(k in l for k in ('seed', 'solid:rod', 'solid:cube', 'nomatch', 'Error', 'error'))))

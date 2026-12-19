"""One-command CPU replay. Use an unused absolute destination."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
os.environ.update(UV_OFFLINE='1',PIP_NO_INDEX='1',PYTHONDONTWRITEBYTECODE='1')
p=argparse.ArgumentParser()
p.add_argument('destination',type=Path)
g=p.add_mutually_exclusive_group()
g.add_argument('--raw',type=Path)
g.add_argument('--cache',type=Path)
args=p.parse_args()
root=args.destination.resolve()
root.mkdir(parents=True,exist_ok=False)
os.environ['MPLCONFIGDIR']=str(root/'.mpl')
package=Path(__file__).resolve().parent


def run(script,*args):
    subprocess.run([sys.executable,'-B',str(package/script),*map(str,args)], check=True)


for seed in ('920130','930150'):
    run('replay.py',root/seed,'--seed',seed)
if args.raw or args.cache:
    for offset in ('1','16'):
        for arm in ('piston','linear','guarded'):
            run('magnetite/check.py',root/offset,arm,'--raw' if args.raw else '--cache',args.raw or args.cache)
run('test_saved.py',root)
run('plot.py',root)

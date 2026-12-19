"""Run the offline checks in order and stop at the first failure. No network, no GPU, no abTEM.
Usage: python verify.py          the checks behind the front-page numbers (about eleven minutes)
       python verify.py --quick  hash check and app self-test only (under half a minute)
       python verify.py --all    also the slower checks of the thermal study, trust tool, denoisers, smoothing and error forecast"""
import subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FAST=[('-I','check.py'),('-E','studies/app-118/app.py','--selftest')]
QUICK=[('-I','check.py'),('-E','studies/rule-118/control.py'),('-E','studies/evidence-118/verify.py'),('-E','studies/convergence-118/verify.py'),
       ('-E','studies/repeat-118/verify.py'),('-E','studies/repeat-118/stress/verify.py'),('-E','studies/ranking-118/verify.py'),('-E','studies/ranking-frames-118/verify.py'),('-E','studies/equivalence-118/verify.py'),('-E','studies/method-118/verify.py'),('-E','studies/ensemble-118/verify.py'),('-E','studies/score-118/verify.py'),('-E','studies/wide-118/verify.py'),('-E','studies/wide-118/held_verify.py'),('-E','studies/judge-118/verify.py'),('-E','studies/app-118/app.py','--selftest')]
SLOW=[('-E','studies/physics-118/verify.py'),('-E','studies/trust-118/verify.py'),('-E','studies/denoisers-118/verify.py'),('-E','studies/smoothing-118/verify.py'),
      ('-E','studies/uncertainty/verify.py'),('-E','studies/trust-118/app.py','--selftest')]
argv=sys.argv[1:]
if '--quick' in argv and '--all' in argv:
    print('Use either --quick or --all, not both.',file=sys.stderr);sys.exit(2)
runs=FAST if '--quick' in argv else QUICK+(SLOW if '--all' in argv else [])
for k,(flag,script,*args) in enumerate(runs,1):
    t=time.time();r=subprocess.run([sys.executable,flag,'-B',str(ROOT/script),*args],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    print('[%d/%d] %-42s %s  %.0f s'%(k,len(runs),' '.join([script,*args]),'ok' if r.returncode==0 else 'FAILED',time.time()-t),flush=True)
    if r.returncode:
        print(r.stdout[-2000:]);print(r.stderr[-2000:]);sys.exit(1)
print('All %d checks passed.'%len(runs))

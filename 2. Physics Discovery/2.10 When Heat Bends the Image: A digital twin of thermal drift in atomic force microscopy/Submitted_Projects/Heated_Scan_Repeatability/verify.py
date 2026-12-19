"""Offline checks. Every subprocess runs sequentially and reads the saved case records."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
def inventory(base,manifest):
    base=base.resolve(strict=True)
    checked=set()
    for entry in (base/manifest).read_text(encoding='utf-8').splitlines():
        expected,rel=entry.split('  ',1)
        path=base/rel
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(base) or rel in checked:
            raise ValueError('Invalid or absent file '+rel)
        with path.open('rb') as f:
            actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected:raise ValueError('Checksum mismatch in '+rel)
        checked.add(rel)
    if not checked:raise ValueError('Empty inventory')
    return len(checked)
def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--files-only',action='store_true',help='Verify archive files with the Python 3.12 standard library only')
    args.add_argument('--full',action='store_true',help='Also recompute all 4,608 stored 16C decisions and run a new example report in temporary space')
    opt=args.parse_args()
    if not __debug__:raise ValueError('Verification needs assertion checks enabled')
    if sys.version_info<(3,11):raise ValueError('Use Python 3.12 for the supplied environment')
    print('PASS',inventory(ROOT,'SHA256SUMS'),'files match the distribution manifest',flush=True)
    if opt.files_only:return
    env=os.environ.copy()
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        env[k]='1'
    env.pop('PYTHONPATH',None);env.pop('PYTHONOPTIMIZE',None)
    done=[];errors=[]
    def check(command,expect=None,cwd=ROOT,allow=(0,),timeout=220):
        try:
            p=subprocess.run([sys.executable,'-X','utf8','-B',*command],cwd=cwd,timeout=timeout,env=env,
                             check=False,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            if p.returncode not in allow or (expect and expect not in p.stdout):
                print('FAILED',' '.join(command),p.returncode,p.stdout[-1200:],flush=True);errors.append(command)
            else:
                print('PASS',' '.join(command),flush=True);done.append(command)
        except subprocess.TimeoutExpired:
            print('TIMEOUT',command[0]);errors.append(command)
    with tempfile.TemporaryDirectory(prefix='thermal-replay-')as addr:
        env['MPLBACKEND']='Agg';env['MPLCONFIGDIR']=addr
        check(['background/twin/replay/verify.py'])
        check(['cycles/verify_saved.py','cycles/repeat'])
        check(['cycles/check_reset.py','background/twin/replay/software'])
        check(['cycles/histories/verify_histories.py'])
        check(['cycles/pricing/check.py'])
        check(['operator/test_inputs.py'])
        check(['operator/test_observed_inputs.py'])
        check(['operator/run_full.py','--example','--check-only','--json'])
        check(['operator/observed.py','--example','--through-s','300','--json'])
        check(['operator/run_full.py','marker','--demo'])
        check(['marker-reader/verify14.py'])
        check(['marker-reader/study14.py','--demo','H'],'CHECK_REFERENCE')
        check(['marker-reader/study14.py','--demo','G'],'NO_CROSSING')
        check(['cooling/demo.py','--index','2560','--index','6656'],'PASS')
        check(['cooling/audit/audit16.py'],'PASS')
        check(['cooling/audit/support16.py'],'observed_floor_matches')
        check(['registration/audit.py'])
        check(['calibration/audit.py'],'PASS')
        if (ROOT/'operator/observed18.py').is_file():
            check(['operator/observed18.py','--example','--through-s','300','--json'])
        if (ROOT/'noise/verify_noise.py').is_file():
            check(['noise/verify_noise.py'])
        check(['operator/channels.py','--example','--json'])
        check(['operator/full_history.py','--example','--error-mK','1'])
        check(['operator/full_history.py','--example','--error-mK','3','--through-s','360','--json'])
        check(['operator/ramp.py','--example','--through-s','5','--json'])
        check(['operator/snapshots.py','--example','--json'])
        check(['operator/snapshots.py','--example','--schedule','--export',str(Path(addr)/'schedule.csv')])
        check(['qualification/check_logic.py'])
        check(['qualification/first_tick.py'])
        if opt.full:
            check(['cooling/demo.py','--all'],'PASS',timeout=480)
            out=Path(addr)/'report'
            check(['operator/run_full.py','--example','--out',str(out)])
            if (out/'COMPLETE.sha256').is_file():
                inventory(out,'COMPLETE.sha256')
                inventory(out/'scan','COMPLETE.sha256')
            else:errors.append(['operator report'])
    if errors:raise SystemExit(f'{len(errors)} verification failures across {len(done)+len(errors)} checks')
    print('PASS',len(done),'offline checks. These reproduce software outputs, not instrument performance.')
if __name__=='__main__':main()

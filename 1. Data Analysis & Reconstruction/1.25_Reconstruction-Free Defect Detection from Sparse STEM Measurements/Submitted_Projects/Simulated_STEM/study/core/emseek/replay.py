"""Reproduce a historical, unmodified five-fraction physical-reader comparison offline."""
import argparse,os,sys,subprocess,importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as core
from common import D,IDS,K,SET,INVENTORY,sha,pins,verify,dump

def inputs(p):
    if p.is_symlink() or not p.is_dir():raise ValueError('Supply regular input directories')
    return p.resolve()

def launch(images,boxes,out):
    images=inputs(images)
    if out.is_symlink() or out.exists() or not out.parent.is_dir() or out.name in ('','.','..'):
        raise ValueError('Use a fresh output directory with an existing parent')
    out=out.absolute()
    if out.resolve().is_relative_to(images) or out.resolve().is_relative_to(boxes.absolute()):
        raise ValueError('Keep outputs separate from inputs')
    out.mkdir(mode=0o700)
    core.O=out
    dump(out/'roster.json',dict(ids=IDS,group='historical-ids',retrospective=True,independence_verified=False,
                    source=sha(INVENTORY),params=sha(SET),source_kit=sha(K/'SHA256SUMS')))
    core.seal('frozen',['roster.json'])
    env={k:v for k,v in os.environ.items() if not k.startswith('EM_REPLAY_')}
    for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
              'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):env[k]='1'
    env.update(EM_REPLAY_IMAGES=str(images),EM_REPLAY_OUT=str(out),EM_REPLAY_STAGE='predict')
    print('Predicting 210 view pairs. No annotation directory is passed to the predictor.',flush=True)
    subprocess.run([sys.executable,'-IB','predict.py'],env=env,cwd=D,check=True)
    manifest=out/'predictions.sha256'
    identity=sha(manifest);verify(manifest)
    print('Predictions sealed',identity,flush=True)
    env.pop('EM_REPLAY_IMAGES')
    env.update(EM_REPLAY_BOXES=str(inputs(boxes)),EM_REPLAY_STAGE='grade',EM_REPLAY_PIN=identity)
    subprocess.run([sys.executable,'-IB','grade.py'],env=env,cwd=D,check=True)
    if sha(manifest)!=identity:raise ValueError('Changed prediction seal')
    for f in ('frozen','predictions','grade'):verify(out/(f+'.sha256'))
    core.seal('complete',['frozen.sha256','predictions.sha256','grade.sha256'])
    print('Completed historical comparison. See summary.csv, paired.csv, decision.json and fit.csv.')

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true',help='verify kit, profile boundaries and dependencies without opening data')
    for opt in ('images','boxes','out'):p.add_argument('--'+opt,type=Path)
    q=p.parse_args()
    pins()
    if q.check:
        if any((q.images,q.boxes,q.out)):p.error('--check takes no data arguments')
        from check import boundaries
        boundaries()
        for name in ('numpy','scipy','Pillow'):print(name,importlib.metadata.version(name))
        print('PASS source integrity and cutoff arithmetic only. No public input accessed.')
        return
    if not all((q.images,q.boxes,q.out)):p.error('provide --images, --boxes and --out together')
    launch(q.images,q.boxes,q.out)
if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,OSError,KeyError,AssertionError,ImportError,subprocess.CalledProcessError,importlib.metadata.PackageNotFoundError) as e:
        print('Stopped.',str(e) or 'Verification failure.','No valid result without complete.sha256.',file=sys.stderr)
        raise SystemExit(2)

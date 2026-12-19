"""Recompute features and stress paths from a local SEM-FASTGym installation."""
from pathlib import Path
import sys,os,io,csv,gzip,argparse
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'code'))
for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[env]='1'
import numpy as np
import cv2
import signals,focus_eval

def check(v,folder,full):
    from sem_fastgym.oob_synth import GridImages,GridSynth,load_bundled_fit
    gi=GridImages(folder,v,cache_size=150)
    syn=GridSynth(gi,load_bundled_fit(v,expected_n_images=len(gi.offsets())-1))
    grid=signals.read(v)
    m=len(grid)//2
    assert m==int(gi.half[0])+2
    n=0
    for i in np.ndindex(grid.shape[:3]):
        d=tuple(j-m for j in i)
        if not full and (d[1] or d[2]):continue
        measured=signals.one(syn.frame(d)[0])
        np.testing.assert_allclose(measured,grid[i],rtol=1e-6,atol=1e-5)
        n+=1
    focus_eval.DATA=folder
    buffer=io.StringIO()
    focus_eval.generate('noise',v,csv.writer(buffer))
    buffer.seek(0)
    with gzip.open(root/'results/focus/noise'/(v+'.csv.gz'),'rt')as f:
        rows=csv.reader(f)
        assert next(rows)==focus_eval.HEADER
        gold=list(rows)
    current=list(csv.reader(buffer))
    assert len(current)==len(gold)==448
    for a,b in zip(current,gold):assert a==b,(a,b)
    print(v,n,'features and',len(gold),'trajectories verified',flush=True)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    a=argparse.ArgumentParser()
    a.add_argument('repository',type=Path)
    a.add_argument('data',type=Path)
    a.add_argument('--volume',default='vol_17')
    a.add_argument('--full',action='store_true',help='Check the whole cube, not just its central focus line.')
    args=a.parse_args()
    sys.path.insert(0,str(args.repository.resolve()))
    cv2.setNumThreads(1)
    if args.volume!='all'and args.volume not in signals.VOLS:raise SystemExit('Unknown volume')
    for v in signals.VOLS if args.volume=='all' else [args.volume]:check(v,args.data.resolve(),args.full)


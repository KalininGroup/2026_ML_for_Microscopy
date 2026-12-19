"""Profile at all original materials, with label blinding and a second implementation check."""
from common import *
from worlds import load_panel,PANELS,select
from profile_gate import profile
from chreal.realfit import make_search
import argparse


def batches(a,lib,f,test):
    p=load_panel(*PANELS[f]);b,g,_,_=select(p)
    s=make_search(p,b,g)
    if test:
        source=a.previous/'test'/('fov%d'%f)/'r000.npy'
        A=np.load(source,allow_pickle=False,mmap_mode='r')
        ii=[0,5,16,20,110,112,270,453]
        z,stats=profile(lib,s,np.asarray(A[ii]),devices=a.dev,chunk=8,limit=1050)
        ref=a.prediction/'test'/('fov%d'%f)/'r000_physical.npz'
        with np.load(ref,allow_pickle=False) as rec:
            target=rec['loss'][ii]
        proposed=z.min(2)
        assert np.array_equal(target.argmin(1),proposed.argmin(1))
        err=float(np.abs(proposed-target).max())
        assert err<2.e-6,err
        print(f,'max absolute disagreement',err,flush=True)
        return err
    out=a.out/('fov%d'%f)
    out.mkdir(exist_ok=True,parents=True)
    for rep in range(4):
        source=a.maps/('fov%d'%f)/('r%03d.npy'%rep)
        code=digest(source.read_bytes())
        assert code==json.loads(source.with_suffix('.json').read_text())['sha256']
        A=np.load(source,mmap_mode='r',allow_pickle=False)
        scores=[]
        for start in range(0,len(A),90):
            piece=out/('r%03d_%04d.npz'%(rep,start))
            if piece.is_file():
                with np.load(piece,allow_pickle=False) as r:
                    assert str(r['source'])==code
                    scores.append(r['loss'])
                continue
            z,stats=profile(lib,s,np.asarray(A[start:start+90]),devices=a.dev,chunk=22,limit=1050)
            best=z.min(2)
            assert np.isfinite(best).all()
            scores.append(best)
            with piece.with_suffix('.temp').open('wb') as fh:np.savez(fh,source=code,loss=best)
            piece.with_suffix('.temp').replace(piece)
            print(f,rep,start+len(z),round(stats['seconds'],1),'s',flush=True)
        loss=np.concatenate(scores)
        assert loss.shape==(426,86)
        np.savez(out/('r%03d.npz'%rep),source=code,loss=loss,names=np.array(lib.names))


def main():
    p=argparse.ArgumentParser()
    for k in ('maps','out','previous','prediction'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    a.dev=list(map(int,a.devices.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    lib=Library()
    checks=[batches(a,lib,f,True) for f in (0,3)]
    save(a.out/'check.json',dict(error=checks,instances=16))
    for f in (0,3):batches(a,lib,f,False)


if __name__=='__main__':main()

"""Generate the combined family shift. Target labels enter only the scoring manifest."""
from common import *
from worlds import draw,SEED
from novel import design,add_grid,eligibility
import argparse,itertools


def make(a):
    SEED['new_family_draw']=FRESH
    lib=Library(names=[])
    stems={'th%03d_e%02d_r%d'%(t,e,r):split for split,values in design().items() for t,e,r in values}
    items=sorted(stems)
    assert len(items)==71
    for name in items:
        assert add_grid(lib,a.solutions/name,'gpu') is None
        assert eligibility(lib.items[-1])['eligible']
    truth=lib.labels()
    families,ids=fold_masks(Library().labels())
    folds=(truth[:,None,1:]==families[None]).all(2)
    assert (folds.sum(1)==1).all()
    assignments=folds.argmax(1)
    assert np.unique(assignments).size==15
    meta=dict(labels=truth.tolist(),folders=items,folds=assignments.tolist(),
              earlier=[stems[k] for k in items],families=families.tolist())
    a.out.mkdir(exist_ok=True,parents=True)
    save(a.out/'design.json',meta)
    plan=[list(x) for x in itertools.product(range(len(items)),STRESS,RENDERERS)]
    for fov in (0,3):
        path=a.out/('fov%d'%fov)
        path.mkdir(exist_ok=True,parents=True)
        for rep in range(4):
            stem=path/('r%03d'%rep)
            data=stem.with_suffix('.npy');inf=stem.with_suffix('.json')
            if data.exists() and inf.exists():
                t=json.loads(inf.read_text())
                assert t['jobs']==plan and t['seed']==FRESH and t['sha256']==digest(data.read_bytes())
                continue
            rows=[];ext=[]
            for k,mode,render in plan:
                y,r=draw(lib.cascade(k),fov,k,rep,'new_family_draw',mode,render)
                rows.append(y);ext.append(r)
            m=np.stack(rows)
            assert m.shape[0]==426 and np.isfinite(m).all()
            save(data,m)
            save(inf,dict(fov=fov,rep=rep,seed=FRESH,jobs=plan,extent=ext,shape=m.shape,sha256=digest(data.read_bytes())))
            print(fov,rep,m.shape,'with clipping',sum(v[0]>0 for v in ext),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--solutions',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    make(p.parse_args())

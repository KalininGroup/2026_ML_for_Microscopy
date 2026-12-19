"""Generate unlisted-parameter data with the fixed renderer in worlds.py."""
from worlds import ROOT, np, Library, block, save, json, sys, Path, argparse, digest
sys.path.insert(0,str(ROOT/'extension'))
from interpolate import add_grid,eligibility,design


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--solutions',type=Path,required=True)
    a=p.parse_args()
    base=Library(names=[])
    splits={}
    for stage,group in design().items():
        for t,e,r in group:
            name='th%03d_e%02d_r%d'%(t,e,r)
            assert name not in splits
            splits[name]=stage
    assert len(splits)==71
    stages=[]
    for stem in sorted(splits):
        assert add_grid(base,a.solutions/stem,'gpu') is None
        assert eligibility(base.items[-1])['eligible']
        stages.append(splits[stem])
    labels=base.labels()
    assert labels.shape==(71,3)
    assert np.min(np.abs(Library().labels()[:,0,None]-labels[:,0]))>.0099
    for fov in [0,3]:
        for rep in range(4):
            block(a.root,'physics',fov,rep,base)
            p=a.root/'physics'/('fov%d'%fov)/('r%03d.json'%rep)
            data=json.loads(p.read_text())
            aux=dict(labels=labels.tolist(),split=stages,names=base.names)
            for k,v in aux.items():assert data.get(k,v)==v
            data.update(aux)
            save(p,data)
            print(fov,rep,data['shape'],data['sha256'][:14],flush=True)


if __name__=='__main__':main()

"""Known-width calibration under the same geometry and cross-validation."""
from common_width import *
import csv

def simulate(a,lib,j):
    sp=Spectrum(j)
    labels=lib.labels()
    rows=[]
    for src in sorted(a.maps.glob('fov%d_*.npz'%j)):
        with np.load(src,allow_pickle=False) as rec:z=dict(rec)
        assert z['fov']==j and z['seed']==SEED_WIDTH
        dest=a.out/'sim'/src.stem
        X=z['signal']
        F=compute(sp,lib,'full',X,a.devices,dest)
        for tag in TESTS:
            out=evaluate(sp,lib,'full',X,F,tag,['full'])
            for parent,true,clipped,trial in zip(z['truth'],z['width'],z['outside'],out,strict=True):
                for fold,item in enumerate(trial):
                    label=labels[parent]
                    rows.append(dict(fov=j,parent=int(parent),true_width=int(true),out_of_range=int(clipped),
                             theta=label[0],epsilon=label[1],ratio=label[2],method=tag,fold=fold,
                             n_columns=int(sp.W[fold].sum()),chosen=item['id'],angle=item['material'][0],
                             width=item['width'],train=item['train'],test=item['held']['full']))
    assert len(rows)==86*2*3*2
    path=a.out/('calibration_fov%d.csv'%j)
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def summarize_csv(folder):
    result={}
    for j in (0,3):
        with (folder/('calibration_fov%d.csv'%j)).open() as f:
            data=list(csv.DictReader(f))
        for true in [2,8]:
            rows=[r for r in data if int(r['true_width'])==true]
            collect={}
            for arm in TESTS:
                for subset in ('all','folds'):
                    d=[r for r in rows if r['method']==arm and ((subset=='all')==(r['fold']=='0'))]
                    vals=lambda k:np.array([float(r[k]) for r in d])
                    assert len(d)==(86 if subset=='all' else 172)
                    width=vals('width')
                    count=abs(vals('theta')-vals('angle'))>.0300000001
                    collect[arm+'_'+subset]=dict(n=len(d),width_median=float(np.median(width)),
                            width_histogram=[int((width==w).sum()) for w in WIDTH],
                            clipped=int((vals('out_of_range')>0).sum()),estimated_wide=int((width>4).sum()),
                            within_two=int((abs(width-true)<=2).sum()),angle_misses=int(count.sum()),
                            exact=int((vals('parent')==vals('chosen')).sum()),loss=float(vals('test').mean()))
            # Compare the same two held-out folds of each material within a family.
            g={}
            for r in rows:
                if r['fold']=='0':continue
                q=g.setdefault((r['epsilon'],r['ratio']),{})
                obs=(r['parent'],r['fold'])
                q.setdefault(obs,{})[r['method']]=float(r['test'])
            assert len(g)==15 and sum(len(q) for q in g.values())==172
            deltas=[]
            for (eps,ratio),q in sorted(g.items()):
                d=np.array([v['original']-v['wide'] for v in q.values()])
                deltas.append(dict(eps=float(eps),ratio=float(ratio),n=len(d),gain=float(d.mean())))
            collect['gain_by_family']=deltas
            dv=np.array([q['gain'] for q in deltas])
            collect['improved_families']=int((dv>1.e-10).sum())
            collect['worse_families']=int((dv< -1.e-10).sum())
            collect['mean_equal_family_gain']=float(dv.mean())
            result['fov%d_width%d'%(j,true)]=collect
    save(folder/'simulations.json',dict(results=result,widths=WIDTH))
    print('calibration complete')

if __name__=='__main__':
    a=cli()
    lib=Library(wcrop=175.)
    for j in (0,3):simulate(a,lib,j)
    summarize_csv(a.out)

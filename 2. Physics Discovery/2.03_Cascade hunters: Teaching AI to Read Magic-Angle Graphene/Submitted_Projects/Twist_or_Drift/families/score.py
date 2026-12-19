"""Form withheld-family predictions and diagnose separately masked and restored controls."""
from common import *
from statistics_family import analyze
import argparse,csv


def combine(arr,targets):
    centered=np.asarray(arr,dtype=np.float64)
    ex=np.exp(centered-centered.max(axis=-1,keepdims=True))
    return (ex@targets)/ex.sum(-1),targets[centered.argmax(-1)]


def compute(a,f):
    lib=Library()
    lab=lib.labels()
    names,group=fold_masks(lab)
    tag='fov%d'%f
    folder=a.logits/tag
    info=json.loads((folder/'rows.json').read_text())
    rows=info['headers']
    m=len(rows)
    assert m==3768
    g=np.array([r['fold'] for r in rows])
    assert np.array_equal(names[g],np.array([r['truth'][1:] for r in rows]))
    hashes=[];loss=[]
    for prev in (False,True):
        for rep in range(4):
            path=(a.previous/'test'/tag/('r%03d_physical.npz'%rep) if prev else a.physical/tag/('r%03d.npz'%rep))
            with np.load(path,allow_pickle=False) as rec:
                if not prev:assert np.array_equal(rec['names'],lib.names)
                hashes.append(str(rec['input_sha' if prev else 'source']))
                z=rec['loss']
                assert z.shape==((516 if prev else 426),86)
                loss.append(z)
    assert digest(''.join(hashes).encode())==info['signature']
    loss=np.concatenate(loss)
    assert np.isfinite(loss).all()
    full_ok=loss.argmin(1)
    masked=np.where(g[:,None]==group[None,:],np.inf,loss).argmin(1)
    assert (group[masked]!=g).all()
    theta=lab[:,0]
    pred={'full_physical':theta[full_ok],'physical':theta[masked]}
    checks=[]
    for arm in ACTUAL:
        assigned=np.zeros(m,int)
        for fold in [-1,*range(15)]:
            use=np.flatnonzero(g==fold) if fold>=0 else np.arange(m)
            valid=np.flatnonzero(group!=fold)
            prefix='complete' if fold<0 else 'fold%02d'%fold
            with np.load(folder/(prefix+'_'+arm+'.npz'),allow_pickle=False) as d:
                assert np.array_equal(d['allowed'],valid) and np.array_equal(d['subset'],use)
                assert str(d['signature'])==info['signature']
                raw=d['logits'].astype('d')
                assert raw.shape==(4,len(use),len(valid)) and np.isfinite(raw).all()
                checks.append(dict(fov=f,arm=arm,fold=fold,weights=d['weights'].tolist(),
                                   n=len(use),allowed=len(valid),replay=float(d['replay_max_difference'])))
            mean=raw.mean(0)
            est,mode=combine(mean,theta[valid])
            if fold==-1:
                pred['full_'+arm],pred['full_'+arm+'_mode']=est,mode
                cut=np.where(g[:,None]==group[None,:],-np.inf,mean)
                pred['masked_'+arm],pred['masked_'+arm+'_mode']=combine(cut,theta)
                continue
            assert np.all(group[valid]!=fold)
            assigned[use]+=1
            pred.setdefault(arm,np.full(m,np.nan))[use]=est
            pred.setdefault(arm+'_mode',np.full(m,np.nan))[use]=mode
            for seed,logits in zip(SEEDS,raw,strict=True):
                col=arm+'_s%d'%seed
                pred.setdefault(col,np.full(m,np.nan))[use]=combine(logits,theta[valid])[0]
        assert np.all(assigned==1)
    assert len(checks)==32 and all(np.isfinite(val).all() for val in pred.values())
    save(a.out/('models_'+tag+'.json'),checks)
    keys=['catalogue','fov','parent','fold','earlier','rep','condition','mode','clipped']
    dest=a.out/('angles_'+tag+'.csv')
    with dest.with_suffix('.partial').open('w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow([*keys,'theta','epsilon','ratio',*pred])
        for i,r in enumerate(rows):
            w.writerow([*(r[k] for k in keys),*r['truth'],*(format(float(v[i]),'.17g') for v in pred.values())])
    dest.with_suffix('.partial').replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('logits','physical','previous','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for f in (0,3):compute(a,f)
    analyze(a.out)

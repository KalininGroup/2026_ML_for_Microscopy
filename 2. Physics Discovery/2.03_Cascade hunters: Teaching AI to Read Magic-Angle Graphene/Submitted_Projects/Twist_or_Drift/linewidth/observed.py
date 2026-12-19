"""Estimate and test a broader response on disjoint gate and energy regions."""
from common_width import *

def nonparametric(sp,Y):
    v={}
    for tag in REGIONS:
        T=sp.maps(Y,tag)[0]
        scores={'mean':[],'interpolation':[]}
        for j in (1,2):
            q=sp.W[j];test=sp.W[3-j]
            x=sp.nu[q]
            J,w=coords(x,np.clip(sp.nu[test],x[0],x[-1]))
            interp=unit(T[q][J]*(1.-w[:,None])+T[q][J+1]*w[:,None])
            mean=unit(T[q].mean(0,keepdims=True))
            for k,arr in [('mean',mean),('interpolation',interp)]:
                scores[k].append(float(loss(arr,T[test]).mean()))
        v[tag]=scores
    return v

def check(reference,lib,sp,F,recovered):
    src=reference/('fits_'+sp.p['key'].replace('/','_')+'.json')
    old=json.loads(src.read_text())['fits']
    r=np.array([[q['train'] for q in old[k]] for k in lib.names])
    d=float(abs(r-F['loss'][0,:4].min(0)).max())
    state=[]
    for j,winner in enumerate(recovered):
        original_name=lib.names[r[:,j].argmin()]
        a=old[original_name][j]
        delta=abs(winner['held']['full']-a['test'])
        state.append(dict(name=original_name,same=winner['name']==original_name,
                          max_error=delta,original_test=a['test']))
        assert state[-1]['same'] and delta<2.e-6
    assert d<2.e-6
    return dict(max_abs_train=d,verification=state)

def study(a,lib,j):
    sp=Spectrum(j);source=sp.X[None]
    p=a.out/('fov%d.json'%j)
    data={'panel':sp.p['key'],'cut':CUTS[j],'widths':WIDTH,'bands':sp.W.sum(1).tolist(),
        'measurements':{},'control':nonparametric(sp,source)}
    for field in TRAIN:
        F=compute(sp,lib,field,source,a.devices,a.out/'cache'/('fov%d'%j)/field)
        rows={}
        for mode in TESTS+list(range(9)):
            tag=mode if isinstance(mode,str) else 'width%02d'%WIDTH[mode]
            rows[tag]=evaluate(sp,lib,field,source,F,mode,REGIONS)[0]
        if field=='full' and a.reference:data['parity']=check(a.reference,lib,sp,F,rows['original'])
        data['measurements'][field]=rows
        save(p,data)

def analyze(root):
    res={};prior=[]
    for j in range(4):
        p=json.loads((root/('fov%d.json'%j)).read_text())
        d=p['measurements'];table={}
        for field in TRAIN:
            summary={}
            for mode,v in d[field].items():
                q={t:float(np.mean([m['held'][t] for m in v[1:]])) for t in REGIONS}
                q.update(widths=[m['width'] for m in v],materials=[m['material'] for m in v],
                         actual=float(v[0]['train']),train=float(np.mean([m['train'] for m in v[1:]])))
                summary[mode]=q
            table[field]=summary
        gains={k:{r:table[k]['original'][r]-table[k]['wide'][r] for r in REGIONS} for k in TRAIN}
        c={k:{n:float(np.mean(u)) for n,u in v.items()} for k,v in p['control'].items()}
        res[p['panel']]=dict(results=table,controls=c,gains=gains,parity=p.get('parity',{}),bands=p['bands'])
        prior.append(gains['full']['full'])
    mean=np.asarray(prior).reshape(2,2).mean(1)
    outcome=dict(panels=res,gain_per_device=mean.tolist(),target=.02,both=bool((mean>=.02).all()))
    save(root/'measured.json',outcome)
    print('surveys and zooms',prior,'per device',mean,'both',outcome['both'],flush=True)

if __name__=='__main__':
    a=cli()
    gold=json.loads((a.out/'verification.json').read_text())
    assert len(gold)==5 and all(v['train_difference']<2.e-8 for v in gold.values())
    lib=Library(wcrop=175.)
    for j in a.fields:study(a,lib,j)
    if a.fields==list(range(4)):analyze(a.out)

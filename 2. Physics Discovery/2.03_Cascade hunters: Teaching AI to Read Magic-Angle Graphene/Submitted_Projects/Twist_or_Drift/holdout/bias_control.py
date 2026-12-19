"""Calibrate a panel-specific solver difference without loading any experimental dI/dV array or angle."""
import argparse,sys,time,json,datetime,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for part in ('src','extension','interaction'):sys.path.insert(0,str(ROOT/part))
from contrast import load_set,plan
from chreal.panels import PANELS,_first_number
from chreal.library import Library,add_qmc,add_run
from chreal.realfit import make_search,select,blocks,estimate,bootstrap,CONFIG
from chreal.engine import fit_maps,Search
from cascade_hunters.forward import make_pseudo,Grid,nuisance_off
from cascade_hunters.io import data_dir
from analyze_real import dump
import re
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
SCANS=list(PANELS)+[('choi2021natphys','fig4a')]
ARMS=['ipt','qmc','LMF','HF','HF2']
def geometry(j):
    ds,panel=SCANS[j]
    root=data_dir()/'experiment'/ds
    with np.load(root/(panel+'.npz'),allow_pickle=False) as t:
        p={k:np.sort(t[k].astype(float)) for k in ('bias','gate')}
    assert all(np.all(np.diff(v)>0)for v in p.values())
    if j<4:
        rec=json.loads((root/'meta.json').read_text())['panels'][panel]
        a,b=[float(rec['gate_to_filling'][k]) for k in ('V_g_nu_minus4','V_g_nu_plus4')]
        vrms=float(re.search(r'V_rms\s*=\s*([\d.]+)\s*mV',rec['lockin']).group(1))
        p.update(V_cnp=(a+b)*.5,dV=(b-a)/8,T_K=_first_number(rec['temperature_K']),V_mod=np.sqrt(2.)*vrms)
    else:p.update(V_cnp=(-4.88+5.41)/2.,dV=(5.41+4.88)/8.,T_K=.4,V_mod=1.)
    p['didv']=np.zeros((len(p['bias']),len(p['gate'])))
    b,g,_,nu=select(p)
    S=make_search(p,b,g) if j<4 else Search(b,g,p['V_cnp'],p['dV'],.4,1.,
          r_cf=tuple(CONFIG['r_cf']),dVcnp=p['dV']*np.linspace(-.20,.20,17),dV_rel=np.linspace(-.08,.08,17))
    return p,b,g,nu,S
def draw(p,j,rng):
    span=1. if j<4 else p['dV']*.1
    q=nuisance_off()
    sign=lambda:rng.choice([-1.,1.])
    q.update(V_cnp=p['V_cnp']+rng.uniform(-span,span),dV_per_nu=p['dV']*(1+rng.uniform(-.04,.04)),
        dE0=rng.uniform(-1.5,1.5),gamma_tip=rng.uniform(-.5,.5),T_exp=p['T_K'],V_mod=p['V_mod'],
        sigma_E=rng.uniform(0,2),sigma_nu=rng.uniform(0,.03),r_cf=1.,
        kappa=sign()*.15*rng.uniform(.7,1.3),c1=sign()*1e-3*rng.uniform(.7,1.3),
        c2=sign()*5e-6*rng.uniform(.7,1.3),noise_white=.035,noise_floor=.012,noise_pink=.01,
        col_jitter=.05,p_glitch=.02,current_noise=.005)
    return q
def synth(p,j,g,b,mat,s):
    rnd=np.random.default_rng(s)
    q=draw(p,j,rnd)
    with np.errstate(over='ignore'):
        X=make_pseudo(mat,q,Grid(b,g),rnd,max_nu_gap=.151,clip_gate=False)['didv']
    assert np.isfinite(X).all(),(j,s,mat.meta)
    return X
def catalogue(a):
    ref=Library(names=[])
    if a.stage=='calibrate':
        add_run(ref,a.ipt,'ipt',1.05,6.,.8)
        add_qmc(ref)
        z,it=load_set(ref,a.reference,a.fields,(105,6,8))
        assert list(it)==ARMS[2:] and len(ref)==5
        assert np.allclose(ref.labels(),[[1.05,6.,.8]])
        return [(r,s,ref.cascade(i),[1.05,6,.8])for r in range(64) for i,s in enumerate(ARMS)]
    lock=a.out/'locked.json'
    assert sha(lock)==(a.out/'locked.sha256').read_text().split()[0]
    tasks=[]
    for t,e,r,f in plan():
        if f!='HF':continue
        z,it=load_set(ref,a.thermal,a.fields,(t,e,r))
        if not all(q['eligible'] for q in z.values()):continue
        i=len(tasks)//2
        for arm in ('HF','HF2'):
            idx=ref.names.index(it[arm]['name'])
            tasks.append((i,arm,ref.cascade(idx),ref.labels()[idx].tolist()))
    assert len(tasks)==170
    return tasks
def matrix(lab):
    nb=int(lab.max()+1)
    rng=np.random.default_rng(CONFIG['seed'])
    n=CONFIG['n_boot']
    groups=rng.choice(np.arange(nb),size=(n,nb))
    counts=np.zeros((n,nb));np.add.at(counts,(np.arange(n)[:,None],groups),1.)
    return counts
def fast(t,lab,weights,labels,check):
    nb=int(lab.max()+1)
    K=t.shape[1]
    a=np.add.reduceat(t.astype(float),np.r_[0,np.flatnonzero(np.diff(lab))+1],axis=2)
    assert a.shape==(86,K,nb)
    pred=[]
    for x in np.array_split(weights,8):
        loss=(x@a.reshape(-1,nb).T).reshape(len(x),86,K)
        pred.append(loss.min(-1).argmin(-1))
    w=np.concatenate(pred)
    if check:
        _,w2=bootstrap(t,lab,CONFIG['n_boot'],CONFIG['seed'])
        assert np.array_equal(w,w2)
    key=np.bincount(w,minlength=86)/len(w)
    return dict(mean=(key@labels).tolist(),best=labels[t[:,0].mean(1).argmin()].tolist(),loss=float(t[:,0].mean(1).min()))
def study(a):
    start=time.monotonic();queue=catalogue(a)
    lib=Library();labels=lib.labels()
    devices=tuple(map(int,a.devices.split(',')))
    folder=a.out/a.stage
    folder.mkdir(exist_ok=True,parents=True)
    seed=912605 if a.stage=='calibrate' else 912606
    n=5 if a.stage=='calibrate' else 4
    for j in range(n):
        p,b,g,nu,S=geometry(j)
        lab=blocks(nu,.25);weights=matrix(lab)
        file=folder/f'panel{j}.json'
        rows=json.loads(file.read_text()) if file.is_file() else []
        assert [(d['rep'],d['arm'],d['params']) for d in rows]==[(u,v,w) for u,v,_,w in queue[:len(rows)]]
        for lo in range(len(rows),len(queue),a.batch):
            q=queue[lo:lo+a.batch]
            X=np.stack([synth(p,j,g,b,mat,[seed,j,r]) for r,_,mat,_ in q])
            z=fit_maps(lib,S,X,devices=devices,topk=32,dtype=np.float32)
            for k,(r,name,_,point) in enumerate(q):
                checked=(lo+k==0)
                values=fast(z['tk_col'][:,k],lab,weights,labels,checked)
                rows.append(dict(rep=r,arm=name,params=point,checked=checked,**values))
            dump(file.with_suffix('.partial'),rows)
            file.with_suffix('.partial').replace(file)
            print(a.stage,j,len(rows),'of',len(queue),round(time.monotonic()-start,1),'sec',round(z['timing']['wall_s'],2),'fit',flush=True)
            del z
        assert len(rows)==len(queue)
    if a.stage=='calibrate':
        from bias_stats import lock
        lock(a.out,False)
        file=a.out/'locked.json';receipt=a.out/'locked.sha256'
        if receipt.exists():assert sha(file)==receipt.read_text().split()[0]
        else:receipt.write_text(sha(file)+'  locked.json\n'+datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('calibrate','check'),required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--batch',type=int,default=20)
    for k in ('ipt','reference','fields','thermal','out'):p.add_argument('--'+k,type=Path,required=True)
    study(p.parse_args())

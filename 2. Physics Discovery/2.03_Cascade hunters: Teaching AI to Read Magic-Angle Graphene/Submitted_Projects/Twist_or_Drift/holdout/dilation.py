"""Fixed, training-selected and other-device-selected symmetric re-scalings."""
from pathlib import Path
import numpy as np
import json,argparse,time
from rebin import (corrected, tl, sha, dump, measurements, PANELS, load_panel, select,
                   make_search, folds, Search, CONFIG, fit_maps_multi, utc)
from dilation_stats import analyze

def masks(lib,k,devices):
    p=load_panel(*PANELS[k]) if k<4 else measurements()
    b,g,X,nu=select(p);W=folds(nu)
    if k<4:G=make_search(p,b,g)
    else:
        G=Search(b,g,p['V_cnp'],p['dV'],p['T_K'],1. if k==4 else np.sqrt(2.),
                 r_cf=tuple(CONFIG['r_cf']),dVcnp=p['dV']*np.linspace(-.20,.20,17),dV_rel=np.linspace(-.08,.08,17))
    R=fit_maps_multi(lib,G,X[None],W,devices=devices,topk=1,dtype=np.float64)
    val=R['tk_col'][:,:,0,0].astype(float)
    tr=R['tk_tot'][:,:,0,0]
    cfg=R['tk_cfg'][:,:,0,0].astype(np.int32)
    assert np.max(abs(np.einsum('ijk,jk->ij',val,W)/W.sum(1)-tr))<1e-7
    V=W[[0,2,1]]
    te=np.einsum('ijk,jk->ij',val,V)/V.sum(1)
    return dict(train=tr,test=te,cfg=cfg)

def make(a):
    dev=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    specs={'base':None,'split':tl.library_specs(tl.load_fits(a.fits))['C2@11.6']}
    for u in range(95,44,-5):specs[str(u)]=('C1',[u/100.])
    dst=a.out;dst.mkdir(exist_ok=True,parents=True)
    lock=dict(plan=sha(Path(__file__).with_name('DILATION.md')),calibration=sha(a.fits),
              transforms=specs,sequence=list(specs))
    file=dst/'design.json'
    if file.exists():assert json.loads(file.read_text())==json.loads(json.dumps(lock))
    else:dump(file,lock)
    for name,spec in specs.items():
        path=dst/(name+'.npz')
        if path.exists():continue
        lib=corrected(spec,'volume')
        print(utc(),'start',name,flush=True)
        tables=[masks(lib,k,dev) for k in range(6)]
        data={k:np.stack([t[k] for t in tables]) for k in tables[0]}
        data.update(labels=lib.labels(),names=np.array(lib.names),design=np.array(sha(file)))
        if name in ('base','split') and a.rebin:
            old=a.rebin/('original_historic.json' if name=='base' else 'C2@11.6_volume.json')
            r=json.loads(old.read_text())
            delta=[]
            same=0
            test=[]
            for j,row in enumerate(r['rows']):
                for h,v in enumerate(row['choices']):
                    i=data['train'][j,:,h].argmin()
                    delta.append(abs(data['train'][j,i,h]-v['train']))
                    if lib.names[i]==v['material']:same+=1
                    test.append(abs(data['test'][j,i,h]-v['test']))
            assert max(delta)<2e-6,max(delta)
            dump(dst/(name+'_check.json'),dict(max_train=float(max(delta)),max_test=float(max(test)),
                         same=same,total=len(delta)))
        with path.with_suffix('.partial').open('wb') as stream:np.savez_compressed(stream,**data)
        path.with_suffix('.partial').replace(path)
        print(utc(),'saved',name,flush=True)
    analyze(dst,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fits',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--rebin',type=Path)
    p.add_argument('--devices',default='0,1,2,3')
    make(p.parse_args())

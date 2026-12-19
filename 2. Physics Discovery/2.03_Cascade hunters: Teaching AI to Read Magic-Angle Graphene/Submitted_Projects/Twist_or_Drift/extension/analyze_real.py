"""Finite-support diagnosis after prediction lock. See EXPERIMENT.md for decision criteria.

No published device angle enters a score or selection. Uses Claude's real-panel
selection and numerical engine, and Codex's additional solver trajectories.
"""
import json,csv,hashlib,sys,argparse
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
for root in (HERE.parent,HERE.parent.parent):
    if (root/'src'/'chreal').exists():
        sys.path.insert(0,str(root/'src'));break
from chreal import engine,realfit,panels,library
from chreal.library import Library,add_run,load_run_npz
from chreal.engine import fit_maps_multi,decode
from chreal.realfit import CONFIG,select,make_search
from chreal.panels import PANELS,load_panel

def dump(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)

def folds(nu):
    x=(nu+CONFIG['nu_max'])/.5
    b=np.floor(x)
    buffer=.5*np.minimum(x-b,np.ceil(x)-x)<.1
    fold=np.where(buffer,-1,b.astype(int)%2)
    W=np.stack([np.ones(len(nu)),fold==0,fold==1]).astype(float)
    assert np.all(W.sum(1)>0) and not (W[1]*W[2]).any()
    return W

def eligibility(it):
    v=np.round(it['nu'][it['nu']>=-1.e-7],6)
    assert len(v)>1 and np.all(np.diff(v)>0)
    # A missing 3.5 is penalized using the full interval straddling it.
    gap=float(np.round(np.max(np.diff(v)[v[:-1]<3.5]),6))
    base=bool(v[0]==0. and v[-1]>=3.5)
    return dict(first=float(v[0]),last=float(v[-1]),n=len(v),gap=gap,
                eligible=base and gap<=.3 and len(v)>=34,strict=base and gap<=.2 and len(v)>=38)

def add_grid(lib,folder,family):
    d=json.loads((folder/'finished.json').read_text())
    rows=list(csv.DictReader((folder/'convergence.csv').open()))
    assert len(rows)==41 and np.allclose([float(r['nu']) for r in rows],np.arange(41)/10)
    conv=[r for r in rows if r['converged']=='True']
    valid=[r for r in conv if abs(float(r['solver_nu'])-float(r['nu']))<.0002]
    if family=='gpu':
        checks=json.loads((folder/'cpu_check.json').read_text())
        assert len(conv)==checks['states'] and checks['max_cpu_difference']<5.e-9
    nu,w,Af,Ac=load_run_npz(folder/'spectrum.npz')
    np.testing.assert_allclose(nu,[float(r['nu']) for r in conv])
    keep=np.isin(nu,[float(r['nu']) for r in valid])
    assert np.count_nonzero(keep)==len(valid)
    name=family+'_'+folder.name
    if not np.any(nu[keep]==0.):
        return dict(name=name,kind=family,theta=d['theta'],eps=d['eps'],w0w1=d['w0w1'],
                    eligible=False,strict=False,reason='missing filling zero',n=len(valid))
    lib.add(name,nu[keep],w,Af[keep],Ac[keep],kind=family,theta=d['theta'],eps=d['eps'],w0w1=d['w0w1'])
    return None

def catalog(a):
    lib=Library(); assert len(lib)==86
    missing=[]
    for family,base in [('gpu',a.grid),('cpu',a.cpu_anchors)]:
        if base:
            for marker in sorted(base.glob('*/finished.json')):
                if family=='gpu' and not (marker.parent/'cpu_check.json').exists():
                    if a.final:raise RuntimeError('Missing CPU check '+str(marker.parent))
                    continue
                excluded=add_grid(lib,marker.parent,family)
                if excluded:missing.append(excluded)
    if a.extra:
        for path in sorted(a.extra.glob('ipt_*_*_*.npz')):
            if path.stem.endswith('_operator'):continue
            _,theta,eps,r=path.stem.split('_')
            if r=='08':r='80'
            name='ipt_'+theta+'_'+eps+'_'+r
            if name in lib.names:continue
            add_run(lib,path,name,int(theta)/100,int(eps)/10,int(r)/100)
        op=a.reference/'ipt_105_55_08_operator.npz'
        if op.exists():add_run(lib,op,'ipt_105_55_80',1.05,5.5,.8)
    meta={}
    for it in lib.items:
        info={key:it[key] for key in ('theta','eps','w0w1','kind')}
        meta[it['name']]={**info,**eligibility(it)}
    assert len(lib)==len(meta)
    if a.final:
        assert sum(d['kind']=='gpu' for d in list(meta.values())+missing)==60
        assert sum(d['kind']=='cpu' for d in list(meta.values())+missing)==4
        assert sum(d['kind']=='ipt-offgrid' for d in meta.values())==10
    return lib,meta,missing

def fingerprint(*args):
    h=hashlib.sha256()
    for arg in args:
        b=arg if isinstance(arg,bytes) else np.ascontiguousarray(arg).tobytes()
        h.update(len(b).to_bytes(8,'big'));h.update(b)
    return h.hexdigest()

def select_panel(lib,p,cache,devices,precision):
    bias,gate,X,nu=select(p)
    S=make_search(p,bias,gate)
    W=folds(nu)
    signature=fingerprint(bias,gate,X,W,S.maps,S.shifts,S.variants,S.T_K,S.V_mod,S.Q,
                          precision.encode(),lib.w,*(Path(f.__file__).read_bytes() for f in (engine,realfit,panels,library)))
    stem=p['key'].replace('/','_')
    path=cache/(stem+'_'+signature[:16]+'.json')
    tab=json.loads(path.read_text()) if path.exists() else {}
    ids=[];dig={}
    for j,it in enumerate(lib.items):
        name=it['name']
        dig[name]=fingerprint(it['nu'],it['Af'],it['Ac'])
        if name not in tab or tab[name]['digest']!=dig[name]:ids.append(j)
    print(p['key'],len(ids),'new candidates,',W.sum(1).astype(int).tolist(),'columns',flush=True)
    if ids:
        R=fit_maps_multi(lib,S,X[None],W,devices=devices,dtype=np.float64 if precision=='64' else np.float32,topk=1,items=ids)
        for jj,j in enumerate(ids):
            it=lib.items[j];configs=[]
            for h in range(3):
                cfg=R['tk_cfg'][jj,h,0,0]
                v=S.nu_cols[int(cfg[1])]
                pos=np.abs(v[:,None]-it['nu'][None,:]).min(1)
                oob=(v<it['nu'].min()-1e-8)|(v>it['nu'].max()+1e-8)
                dist=pos>.100000001
                col=R['tk_col'][jj,h,0,0].astype(float)
                loss=float(R['tk_tot'][jj,h,0,0])
                assert abs(loss-np.average(col,weights=W[h]))<2e-6
                valid=3-h if h>0 else 0
                clip=lambda mask:dict(n=int(mask.sum()),clipped=int((oob&mask).sum()),
                            beyond_tenth=int((dist&mask).sum()),max_distance=float(pos[mask].max()))
                configs.append(dict(train=loss,test=float(np.average(col,weights=W[valid])),config=decode(S,cfg),
                                    train_extent=clip(W[h]>0),test_extent=clip(W[valid]>0)))
            tab[it['name']]=dict(digest=dig[it['name']],fits=configs)
        dump(path,tab)
    return dict(fold_sizes=W.sum(1).astype(int).tolist(),n_bias=len(bias),
                fits={n:tab[n]['fits'] for n in lib.names},signature=signature)

def subsets(meta):
    def filt(names,**criteria):
        return [n for n in names if all(meta[n][key]==v for key,v in criteria.items())]
    original=filt(meta,kind='ipt-grid')
    extended=filt(meta,kind='gpu',eligible=True)
    strict=filt(meta,kind='gpu',strict=True)
    cpu=filt(meta,kind='cpu',eligible=True)
    hi=[n for n in extended if meta[n]['theta']>1.10]
    lo=[n for n in extended if meta[n]['theta']<1.]
    included=filt(original,eligible=True)
    subset=filt(original,strict=True)
    off=filt(meta,kind='ipt-offgrid')
    centre=filt(original,eps=6.,w0w1=.8)
    mid=filt(off,eps=6.,w0w1=.8)
    anchors=filt(extended,eps=6.,w0w1=.8)
    variants={'original':original,'expanded':original+extended,'upper_added':original+hi,'lower_added':original+lo,
              'upper_only':hi,'lower_only':lo,'strict_added':original+strict,
              'matched_original':included,'matched_expanded':included+extended,
              'strict_original':subset,'strict_matched':subset+strict,
              'anchors_gpu':original+anchors,'anchors_cpu':original+cpu,
              'family_original':centre,'family_midpoints':centre+mid,'with_midpoints':original+mid,
              'with_offgrid':original+off,'all_new':original+extended+off}
    if len(cpu)==4:
        variants['replace_anchors']=original+[n for n in extended if n not in anchors]+cpu
    for n in off:
        variants['add_'+n]=original+[n]
    return {k:v for k,v in variants.items() if v}

def decision(names,tables,meta):
    picked=[]
    for h in range(3):
        # Both scans of a device have equal weight, even for unequal column counts.
        tr=[np.mean([z['fits'][n][h]['train'] for z in tables.values()]) for n in names]
        best=int(np.argmin(tr))
        n=names[best]
        rows={k:t['fits'][n][h] for k,t in tables.items()}
        picked.append(dict(name=n,theta=meta[n]['theta'],eps=meta[n]['eps'],ratio=meta[n]['w0w1'],
                           train=float(tr[best]),test=float(np.mean([row['test'] for row in rows.values()]))))
    return dict(count=len(names),all=picked[0],folds=picked[1:],heldout=.5*(picked[1]['test']+picked[2]['test']))

def evaluate(tables,meta,blind):
    sets=subsets(meta)
    objects={k:{k:v} for k,v in tables.items()}
    for key in ('wong2020','oh2021'):
        objects[key]={k:v for k,v in tables.items() if k.startswith(key+'/')}
        assert len(objects[key])==2
    results={};check={}
    for s,t in objects.items():
        cmp={k:decision(names,t,meta) for k,names in sets.items()}
        base=cmp['original']
        if s in blind:
            ref=blind[s]['primary']
            check[s]=dict(same_minimizer=ref['best_name']==base['all']['name'],
                          abs_loss_difference=abs(base['all']['train']-ref['best_misfit']))
            assert check[s]['abs_loss_difference']<2e-6 and check[s]['same_minimizer'],s
        for result in cmp.values():
            result['heldout_change']=result['heldout']-base['heldout']
            result['train_change']=result['all']['train']-base['all']['train']
            result['upper_selected_twice']=all(z['theta']>1.1 for z in result['folds'])
        assert cmp['expanded']['train_change']<=1.e-10
        print(s,'base',round(base['all']['train'],5),round(base['heldout'],5),
              'extended',cmp['expanded']['all']['name'],round(cmp['expanded']['heldout_change'],6),
              'folds',[z['theta'] for z in cmp['expanded']['folds']],flush=True)
        results[s]=cmp
    rescued={}
    for k in ('expanded','upper_added','lower_added','strict_added','replace_anchors'):
        if k not in sets:continue
        rescued[k]=all(results[s][k]['heldout_change']<0 and results[s][k]['upper_selected_twice']
                       for s in tables if s.startswith('oh2021/'))
    return dict(sets=sets,comparison=results,baseline_check=check,oh_rescue=rescued)

def main():
    parser=argparse.ArgumentParser()
    for key in ('grid','cpu_anchors','extra','reference','cache','out'):
        parser.add_argument('--'+key.replace('_','-'),type=Path,required=key in ('reference','cache','out'))
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--precision',choices=['32','64'],default='64')
    parser.add_argument('--final',action='store_true',help='Require all planned sweeps and CPU checks.')
    a=parser.parse_args()
    a.cache.mkdir(exist_ok=True,parents=True);a.out.mkdir(exist_ok=True,parents=True)
    lib,meta,missing=catalog(a)
    devices=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    tables={}
    for key,scan in PANELS:
        p=load_panel(key,scan)
        tables[p['key']]=select_panel(lib,p,a.cache,devices,a.precision)
    blind=json.loads((a.reference/'blind_fit.json').read_text())['panels']
    assert set(blind)==set(tables)
    info=evaluate(tables,meta,blind)
    info.update(final=a.final,missing=missing,catalog=meta,precision=a.precision,
                folds={k:t['fold_sizes'] for k,t in tables.items()})
    dump(a.out/'boundary.json',info)
    for k,t in tables.items():dump(a.out/('fits_'+k.replace('/','_')+'.json'),t)
    print('Oh both panels improved with upper solutions in both directions:',info['oh_rescue']['expanded'])

if __name__=='__main__':main()

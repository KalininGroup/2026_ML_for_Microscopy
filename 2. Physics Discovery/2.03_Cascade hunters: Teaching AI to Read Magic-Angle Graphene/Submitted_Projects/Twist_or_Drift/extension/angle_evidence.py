"""Decompose the fitted angular gap by energy and nominal filling, including held-out columns."""
from pathlib import Path
import numpy as np
import json,argparse
from analyze_real import (Library, add_grid, eligibility, select_panel, decision, load_panel, PANELS, select,
                          make_search, folds, dump, engine)
from functools import lru_cache


def catalogue(a):
    lib=Library()
    groups={'original':lib.names}
    assert len(lib)==86
    exclusion={}
    for tag,base,n in [('interlaced',a.mesh,71),('boundary',a.boundary,60)]:
        targets=sorted(base.glob('*/finished.json'))
        assert len(targets)==n
        groups[tag]=[]
        for f in targets:
            missing=add_grid(lib,f.parent,'gpu')
            if missing:
                exclusion[f.parent.name]=missing
                continue
            it=lib.items[-1]
            status=eligibility(it)
            if status['eligible']:groups[tag].append(it['name'])
            else:exclusion[f.parent.name]=status
    meta={it['name']:dict(**{k:it[k] for k in ('theta','eps','w0w1')},**eligibility(it)) for it in lib.items}
    assert len(meta)==len(lib) and all(0.<d['theta']<2. for d in meta.values())
    sets={'original':groups['original'],'mesh':groups['original']+groups['interlaced'],
          'boundary':groups['original']+groups['boundary'],
          'union':sum(groups.values(),[])}
    for k,names in list(sets.items()):
        sets[k+'_strict']=[n for n in names if meta[n]['strict']]
        assert len(names)==len(set(names))
    return lib,sets,meta,exclusion


def masks(bias,nu,key,features):
    b=bias[None,:]
    u=nu[:,None]
    edges=[0.,4.,12.,20.,40.,60.]
    indexes=np.searchsorted(np.array(edges[1:])+1.e-6,abs(b))
    assert indexes.max()<5
    e={'%02d_%02d'%(l,h):indexes==i for i,(l,h) in enumerate(zip(edges[:-1],edges[1:]))}
    sign={'negative':b<0,'nonnegative':b>=0}
    near=np.abs(u-np.rint(u))<=.15+1.e-10
    filling={'near_integer':near,'middle':~near}
    ans=dict(absolute_bias=e,signed_bias={a+'_'+k:v&s for a,s in sign.items() for k,v in e.items()},filling=filling)
    if 'low_res' in key or key=='oh2021/fig1c':
        vals=features[key]['default']['branch'][5:]
        assert len(vals)==3 and all(v<0. for v in vals)
        peak=np.zeros((len(nu),len(bias)),bool)
        for i,v in enumerate(vals,1):
            peak|=(abs(u-(i+.50))<=.15+1.e-10)&(abs(b-v)<=4.+1.e-6)
        ans['side']={'inside':peak,'outside':~peak}
    return ans


def compare(lib,p,table,sets,meta,features):
    bias,gate,X,nu=select(p)
    S=make_search(p,bias,gate)
    x=engine.prep_maps(X[None],S.Q)[0]
    assert np.min(np.linalg.norm(x,axis=1))>.9999999
    W=folds(nu).astype(bool)
    keys=lib.names
    key=p['key']
    masks0=masks(bias,nu,key,features)
    read=table['fits']
    reference=1.06 if key.startswith('wong') else 1.13
    errors=[]; storage=[]

    @lru_cache(maxsize=240)
    def residual(name,h):
        k=keys.index(name)
        rec=read[name][h]
        c=rec['config']
        r=np.asarray(lib.rows(k,S.T_K,S.V_mod,c['sigma_E'],c['r_cf']),float)
        v=lib.items[k]['nu']
        # Reconstruct the profiled prediction independently by column.
        assigned=engine.nearest_index(v,(gate-c['V_cnp'])/c['dV_per_nu'])
        y=np.stack([np.interp(bias-(c['dE0']+c['gamma_tip']*v[j]),lib.w,r[j]) for j in assigned])
        y-=y@S.Q@S.Q.T
        y/=np.maximum(1.e-25,np.linalg.norm(y,axis=1)[:,None])
        scale=np.clip((x*y).sum(1),0,None)
        pixels=(x-scale[:,None]*y)**2
        loss=pixels.sum(1)
        # Audit against the library's continuous loss in float64.  The search
        # stores tk_tot in float64 but casts tk_col to float32 even in a
        # float64 search. Verify the serialization error separately.
        sh=np.array([[c['dE0'],c['gamma_tip']]])
        T=engine._theory_tensor(np,r,lib.w0,lib.dw,v,S.bias,sh,S.Q)
        obj=1.-np.maximum((x*T[assigned]).sum(1),0.)**2
        valid=W[3-h if h else 0]
        errors.extend([np.max(abs(loss-obj)), abs(obj[W[h]].mean()-rec['train'])])
        assert max(errors)<1.e-11,(name,h,key,errors[-2:])
        packed=obj.astype(np.float32).astype(float)
        storage.append(abs(obj[valid].mean()-rec['test']))
        assert storage[-1]<3.1e-8 and abs(packed[valid].mean()-rec['test'])<1.e-10
        return pixels,obj

    def paired(names,kind,test):
        closest=min(abs(meta[n]['theta']-reference) for n in names)
        rows=[];delta=np.zeros_like(x);saw=np.zeros(len(nu),bool)
        for h in ([1,2] if test else [0]):
            train=lambda n:read[n][h]['train']
            win=min(names,key=train)
            if kind=='runner':
                other=[n for n in names if abs(meta[n]['theta']-meta[win]['theta'])>1e-8]
            else:
                other=[n for n in names if abs(meta[n]['theta']-reference)<=closest+1e-8]
            alt=min(other,key=train)
            keep=W[3-h if h else 0]
            assert not np.any(keep&saw)
            a,ar=residual(alt,h)
            b,br=residual(win,h)
            gap=float((ar-br)[keep].mean())
            pixels=a-b
            errors.append(abs(pixels.sum(1)[keep].mean()-gap))
            assert errors[-1]<1.e-9
            delta[keep]=pixels[keep]
            saw|=keep
            rows.append(dict(h=h,winner=win,control=alt,n=int(keep.sum()),gap=gap))
        norm=int(saw.sum())
        assert norm>0
        total=float(delta.sum()/norm)
        assert abs(sum(v['gap']*v['n'] for v in rows)/norm-total)<1.e-9
        out={}
        for section,mapping in masks0.items():
            segments={}
            for name,flag in mapping.items():
                hit=np.broadcast_to(flag,delta.shape)&saw[:,None]
                segments[name]=dict(mass=float(delta[hit].sum()/norm),pixels=int(hit.sum()),
                                    share=float(hit.sum()/norm/len(bias)))
            assert abs(sum(x['mass'] for x in segments.values())-total)<1.e-9
            assert sum(x['pixels'] for x in segments.values())==norm*len(bias)
            out[section]=segments
        return dict(n_columns=norm,gap=total,folds=rows,contributions=out)
    result={k:{cond:{kind:paired(names,kind,cond=='held') for kind in ('runner','reference')}
             for cond in ('full','held')} for k,names in sets.items() if not k.endswith('_strict')}
    return dict(reference=reference,max_error=float(max(errors)),n_checked=len(errors),
                max_column_storage_error=float(max(storage)),result=result)


def main():
    parser=argparse.ArgumentParser()
    for arg in ('mesh','boundary','cache','out','features'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    a=parser.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    a.out.mkdir(parents=True,exist_ok=True)
    lib,sets,meta,exclude=catalogue(a)
    devices=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    features=json.loads(a.features.read_text())['experiment']
    surveys={}
    charts={}
    for panel in PANELS:
        p=load_panel(*panel)
        name=p['key']
        table=select_panel(lib,p,a.cache,devices,'64')
        surveys[name]=table
        charts[name]=compare(lib,p,table,sets,meta,features)
        print(name,'max reconstruction error',charts[name]['max_error'],flush=True)
    groups={key:[key] for key in surveys}
    for dev in ('wong2020','oh2021'):
        groups[dev]=[k for k in surveys if k.startswith(dev+'/')]
        assert len(groups[dev])==2
    overall={}
    for tag,allowed in groups.items():
        local={k:surveys[k] for k in allowed}
        overall[tag]={k:decision(names,local,meta) for k,names in sets.items()}
        print(tag,{k:(d['all']['theta'],round(d['heldout'],5)) for k,d in overall[tag].items()
                   if not k.endswith('strict')},flush=True)
    dump(a.out/'angles.json',dict(decisions=overall,disqualified=exclude,counts={k:len(n) for k,n in sets.items()}))
    dump(a.out/'regions.json',charts)


if __name__=='__main__':main()

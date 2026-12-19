"""Measured, support-matched interaction comparisons. No author-angle input."""
from pathlib import Path
import numpy as np,sys,json,argparse
from scipy.interpolate import interp1d
from grid import plan,key
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'extension'))
from thermal_analysis import (SPECS,add_checked,table,thermal_folder,support,restriction,spectrum,
                     ticks,normalized,tv,stats,Library,material,slug,decision,dump,eligibility,
                     load_panel,PANELS,select_panel)
ARMS=('LMF','HF','HF2')

def load_set(lib,thermal,root,xyz):
    info,objects={},{}
    for arm in ARMS:
        d=thermal_folder(thermal,xyz,11.6) if arm=='LMF' else root/key(*xyz,arm)
        if arm!='LMF':
            r=json.loads((d/'projection.json').read_text())
            assert r['field']==arm and r['max_projection_error']<1e-10
        obj,entry=add_checked(lib,d)
        assert material(entry)==xyz and entry['T']==11.6
        objects[arm]=obj
        info[arm]=entry
    return info,objects

def check(a):
    lib=Library(names=[])
    info,items=load_set(lib,a.reference,a.root,(105,6,8))
    assert all(x is not None for x in items.values())
    rows=support(list(items.values()))
    occ,Y,qmc=table('cascade_plot_2','aw_tot.dat',lib.w)
    y=interp1d(occ-12.,Y,axis=0,bounds_error=True)(rows/10.)
    comparisons={}
    for tag,opts in SPECS.items():
        ref=normalized(y,lib.w,*opts)
        dist={f:tv(normalized(spectrum(it,rows),lib.w,*opts),ref) for f,it in items.items()}
        comparisons[tag]={f:dict(**stats(v),values=v.tolist(),better_than_lmf=int((v<dist['LMF']).sum()))
                          for f,v in dist.items()}
    out=dict(temperatures=11.6,parameters=[1.05,6,.8],qmc=qmc,states=info,rows=(rows/10.).tolist(),comparison=comparisons)
    dump(a.out/'conditional.json',out)
    print('matched reference',len(rows),{f:q['mean'] for f,q in comparisons['main'].items()})

def run(a):
    check(a)
    if a.stage=='reference':return
    if a.stage=='grid':
        assert len(json.loads((a.root/'verification.json').read_text()))==174
        assert len(json.loads((a.thermal/'verification.json').read_text()))==172
    lib=Library(names=[])
    material_sets={k:{x:[] for x in ARMS} for k in ('eligible','strict','shared')}
    roster={}
    for t,e,r,mode in plan():
        if mode!='HF':continue
        point=(t,e,r)
        need=[a.root/key(*point,f)/'cpu_check.json' for f in ARMS[1:]]
        if a.stage=='pilot' and not all(f.exists() for f in need):continue
        info,items=load_set(lib,a.thermal,a.root,point)
        entry=roster[slug(point)]=dict(original=info)
        if not all(q['eligible'] for q in info.values()):continue
        for arm,item in items.items():
            material_sets['eligible'][arm].append(item['name'])
            if all(q['strict'] for q in info.values()):material_sets['strict'][arm].append(item['name'])
        common=support(list(items.values()),40)
        assert 0 in common and len(common)>1
        shared={arm:restriction(lib,it,common,'rows') for arm,it in items.items()}
        conf=entry['shared']={arm:dict(name=it['name'],**eligibility(it)) for arm,it in shared.items()}
        if all(x['eligible'] for x in conf.values()):
            for arm,it in shared.items():
                assert np.array_equal(ticks(it)[ticks(it)>=0],common)
                material_sets['shared'][arm].append(it['name'])
    print('roster',len(roster),'paired',[(k,len(v['LMF'])) for k,v in material_sets.items()],flush=True)
    libmap={it['name']:it for it in lib.items}
    dump(a.out/'roster.json',dict(roster=roster,sets=material_sets))
    if a.stage=='pilot':
        print('pilot only, no measured scores')
        return
    assert len(roster)==86
    names=set(sum([sum(group.values(),[]) for group in material_sets.values()],[]))
    lib.items=[it for it in lib.items if it['name'] in names]
    assert set(lib.names)==names
    tables={}
    a.cache.mkdir(parents=True,exist_ok=True)
    devs=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    for panel in PANELS:
        p=load_panel(*panel)
        tables[p['key']]=select_panel(lib,p,a.cache,devs,'64')
        dump(a.out/(p['key'].replace('/','_')+'.json'),tables[p['key']])
    devices=['wong2020','oh2021']
    trials={k:{k:v} for k,v in tables.items()}
    for d in devices:
        trials[d]={k:v for k,v in tables.items() if k.split('/')[0]==d}
        assert len(trials[d])==2
    contrasts={}
    for tag,group in material_sets.items():
        assert all([material(libmap[n]) for n in group[arm]]==[material(libmap[n]) for n in group['LMF']] for arm in ARMS)
        n=len(group['LMF'])
        results=contrasts[tag]=dict(n=n,sparse=n<20,scans={})
        if not n:continue
        for label,tabs in trials.items():
            q=results['scans'][label]={}
            for arm,choices in list(group.items())+[('any',sum(group.values(),[]))]:
                pick=decision(choices,tabs,libmap)
                for j,item in enumerate([pick['all']]+pick['folds']):
                    item['field']=next(k for k in ARMS if item['name'] in group[k])
                    item['panels']={x:r['fits'][item['name']][j] for x,r in tabs.items()}
                q[arm]=pick
            q['gain']={x+'_'+y:q[x]['heldout']-q[y]['heldout'] for x,y in
                   [('LMF','HF'),('LMF','HF2'),('HF','HF2'),('LMF','any')]}
        print(tag,{d:results['scans'][d]['gain'] for d in devices},flush=True)
    main=contrasts['eligible']['scans']
    shared=contrasts['shared']['scans']
    criterion=all(d in main and d in shared and main[d]['gain']['LMF_HF2']>=.02 and
                  shared[d]['gain']['LMF_HF2']>0 for d in devices)
    dump(a.out/'measured.json',dict(results=contrasts,criterion=criterion))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--thermal',type=Path,default=Path('thermal_grid'))
    p.add_argument('--cache',type=Path,default=Path('fit_cache'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--stage',choices=['reference','pilot','grid'],required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    run(a)

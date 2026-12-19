"""Evaluate the sealed ranks against prior links and reference assignments."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from shared import *
from diagnose import inspect
from summarize import test,byfield
from methods import good

def diagnostics(ds,tag,before,after,t,rows):
    cut=t['cut']
    pair_table=[]
    stages=[]
    for j,(row,(A,B,e,l),(y,ids))in enumerate(zip(rows,predictions(ds,tag),ground(ds,tag),strict=True)):
        sl=slice(*cut[j:j+2])
        ix=before['k'][sl]
        pair=e[ix]; x=A[:,:2].astype(float)
        assert np.array_equal(ix,np.flatnonzero((l>=0).all(1)))
        matched=ids[:,0]
        a=inspect(x,pair,y,matched)
        mr=margin(x,pair)
        assert np.all(mr>=-1.e-8)
        assert np.array_equal(a['sites'],t['sites'][sl])
        adj=t['adjacent'][sl]
        assert np.array_equal(a['sites']&(a['excess']<=0),adj)
        # When only the ordering flipped, no ordering gap can exceed the 4r bound.
        assert not np.any(a['flip']&(mr>8+1e-8))
        ok=good({k:v[sl]for k,v in t.items() if k!='cut'})
        same=t['same'][sl]
        causes=dict(no_reference=a['empty'],shared_only=a['collision'],alternative=a['alternative'],
                    missing_competitor=a['hidden'],ordering=a['flip'],identity=adj&~same,
                    spacing=adj&same&~ok,usable=ok)
        assert np.all(np.sum(list(causes.values()),axis=0)==1)
        n=len(pair); take=(n+1)//2
        base=dict(dataset=ds,tag=tag,id=row['image_id'],group=row['group_id'])
        masks={'all':np.ones(n,bool),'pixels':before['pixels'][sl]<=take,
               'confidence':before['all_conf'][sl]<=take,'combined':after['combined'][sl]<=take}
        for name,mask in masks.items():
            assert int(mask.sum())==(n if name=='all' else take)
            r=dict(**base,method=name,accepted=int(mask.sum()))
            r.update({k:int((v&mask).sum())for k,v in causes.items()})
            for code,eps in [('025',.25),('050',.5),('100',1.)]:
                for key in ('ordering','missing_competitor'):
                    r[key+'_within_'+code]=int((mask&causes[key]&(a['excess']<=eps)).sum())
                r['usable_if_near_'+code]=int((mask&(~adj)&same&(np.abs(t['smerr'][sl])<=.5)&(a['excess']<=eps)).sum())
            bad=mask&a['sites']&~adj
            for label,lim in [('025',1.025),('050',1.05)]:
                r['near_rel_'+label]=int((bad&(a['rho']<=lim)).sum())
            r['near10']=int((bad&(a['rho']<=1.1)).sum())
            r['near10_ordering']=int((bad&a['flip']&(a['rho']<=1.1)).sum())
            r['unmatched_nearest_occupied']=int((mask&~a['sites']&a['occupied']).sum())
            r['unmatched_pitch_known']=int((mask&np.isfinite(a['scale'])).sum())
            r['unmatched_beyond_half_pitch']=int((mask&(a['scale']>.5)).sum())
            r['gap_over_8_both_matched']=int((mask&a['sites']&(mr>8+1.e-8)).sum())
            r['gap_over_8_nonadjacent']=int((mask&a['hidden']&(mr>8+1.e-8)).sum())
            stages.append(r)
        if ds=='wei' and tag=='unet':
            def npx(a):return round(float(a),7)if np.isfinite(a)else ''
            for i,(u,v)in enumerate(pair):
                label=next(k for k,a1 in causes.items()if a1[i])
                pair_table.append(dict(id=base['id'],edge=int(ix[i]),first=int(u),second=int(v),first_ref=int(a['ids'][i,0]),
                    second_ref=int(a['ids'][i,1]),reason=label,rho=npx(a['rho'][i]),distance_in_pitch=npx(a['scale'][i]),raw_gap=npx(mr[i]),reference_excess=npx(a['excess'][i]),
                    matched_excess=npx(a['reduced'][i]),furthest_nearest=npx(a['distance'][i]),smoothed_error=npx(t['smerr'][sl][i]),
                    **{k:int(vv[i]) for k,vv in masks.items() if k!='all'}))
    return stages,pair_table

def score():
    start=stamp();lock=check()
    seal=get(out/'seal.json')
    assert seal['lock']==lock and start>=seal['at']and len(seal['files'])==2*len(cohorts)
    for k,h in seal['files'].items():assert H(out/k)==h,k
    diag=[];fields=[];scores={};all_stages=[];case=[]
    for ds in cohorts:
        rows=idx(ds)
        groups=[v['group_id']for v in rows]
        for tag in tags:
            k=ds+'/'+tag
            before=past(ds,tag,'ranks')
            t=past(ds,tag,'scoring')
            after=readnp(out/(k+'.npz'))
            assert np.array_equal(t['cut'],before['cut'])and np.array_equal(after['cut'],before['cut'])
            for family in [before,after]:
                c=family['cut']
                for method,order in family.items():
                    if method in ('k','cut'):continue
                    assert np.array_equal(np.sort(order+np.repeat(c[:-1],np.diff(c))-1),np.arange(c[-1]))
            assert set(before)&set(after)=={'cut'}
            d=byfield({**before,**after},t,50)
            methods=['combined']+[m for m in before if m not in ('k','cut')]+[m for m in after if m not in ('combined','cut')]+['uniform']
            entry=test(d,groups,methods,boot=ds!='blur')
            if ds=='wei':
                omit=np.array([r['image_id']not in ('wei-0265','wei-0269') for r in rows])
                assert sum(~omit)==2
                entry['omit_two']=test(d,groups,methods,subset=omit)
            entry['mutual_vs_conf']=test(d,groups,['mutual','all_conf','mutual_swap'],boot=ds=='wei')
            scores[k]=entry
            for i,row in enumerate(rows):
                fields.append(dict(dataset=ds,tag=tag,id=row['image_id'],group=row['group_id'],n=d['n'][i],accepted=d['accepted'][i],
                    **{m:d[m+'_usable'][i]for m in methods}))
            part,audit=diagnostics(ds,tag,before,after,t,rows)
            for name in ('all','pixels','confidence','combined'):
                group=[v for v in part if v['method']==name]
                totals={kk:sum(v[kk]for v in group)for kk in group[0] if isinstance(group[0][kk],int)}
                if name!='all':
                    expected=entry['hits']['all_conf'if name=='confidence'else name]
                    assert totals['usable']==expected
                diag.append(dict(dataset=ds,tag=tag,method=name,**totals))
            all_stages.extend(part);case.extend(audit)
            print(k,entry['accepted'],entry['best'],round(entry['effect_pp'],3),flush=True)
    old=next(r for r in diag if r['dataset']=='wei' and r['tag']=='unet' and r['method']=='pixels')
    assert old['no_reference']+old['shared_only']+old['alternative']==2989
    assert old['missing_competitor']+old['ordering']==2266
    assert [old[k]for k in ('accepted','identity','spacing','usable')]==[11162,21,1293,4593]
    assert len(case)==22284
    r=[a for a in all_stages if a['dataset']=='wei' and a['tag']=='unet' and a['method']=='pixels']
    g,rev=np.unique([a['group']for a in r],return_inverse=True)
    total=lambda key:np.bincount(rev,weights=[a[key]for a in r])
    den=total('ordering')+total('missing_competitor')
    assert den.sum()==2266 and len(g)==64
    rng=np.random.default_rng(118)
    ix=rng.integers(0,len(g),size=(10000,len(g)))
    assert np.all(den[ix].sum(1)>0)
    rates={}
    for key in ('near10','ordering','missing_competitor','near10_ordering'):
        num=total(key)
        ratios=num[ix].sum(1)/den[ix].sum(1)
        rates[key]=dict(count=int(num.sum()),den=int(den.sum()),pooled=float(num.sum()/den.sum()),
            interval=np.quantile(ratios,[.025,.975]).tolist(),equal_active_groups=float((num[den>0]/den[den>0]).mean()),active=int(sum(den>0)))
    put(out/'attribution.json',rates)
    put(out/'metrics.json',scores)
    for name,r in [('retained',fields),('stages',diag),('by-field',all_stages),('wei-unet-pairs',case)]:writecsv(out/(name+'.csv'),r)
    put(out/'scored.json',dict(at=stamp(),started=start,seal=H(out/'seal.json'),lock=lock,files={
        f.name:H(f)for f in sorted(out.iterdir())if f.is_file()and f.name!='seal.json'}))
if __name__=='__main__':score()

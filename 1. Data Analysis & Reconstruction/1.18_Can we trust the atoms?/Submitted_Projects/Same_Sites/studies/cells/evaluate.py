"""Only after local proposal tables have been sealed. Assignments nominate requested centres."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
from scipy.stats import rankdata
from collections import Counter
methods=['combined','confidence','drift','gap','gap_both','central','centermove','motion','raw_conf','symmetry','shuffled']
def percentile(v):
    return (rankdata(v,method='average')-.5)/max(1,len(v))
def ranks(p,ix,token):
    vals={k:p[k][ix] for k in methods if k not in ('combined','shuffled')}
    conf=percentile(vals['confidence']);drift=percentile(vals['drift'])
    vals['combined']=conf+drift
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(token.encode()).digest()[:8],'little'))
    vals['shuffled']=conf+rng.permutation(drift)
    return {k:np.argsort(np.argsort(-v,kind='stable'))+1 for k,v in vals.items()}
def accurate(proposed,target):
    # Rows are [centre,corner,corner,corner,corner]. Corner order is irrelevant to the centroid.
    return (target>=0).all(1)&(proposed[:,0]==target[:,0])&(np.sort(proposed[:,1:])==np.sort(target[:,1:])).all(1)
def optional(x):
    return float(x)if np.isfinite(x)else ''
def evaluate(rec,tag,p,A,B,y,ids):
    name=rec['image_id'];g=rec['group'];pm=rec['pm']
    cells=np.array(rec['vertices'],int)[:,[4,0,1,2,3]]
    target0=ids[cells,0];target1=ids[cells,1]
    center=target0[:,0]
    n=len(center)
    assert np.all(np.array(rec['inside']))and not (rec['duplicates']or rec['bad']or rec['dual'])
    assert len(set(cells[:,0]))==n
    valid=center>=0
    candidate=valid&p['complete'][np.maximum(center,0)]
    which=np.flatnonzero(candidate)
    # A proposal on an exact tie is placed by raw detection row only.
    which=which[np.argsort(center[which],kind='stable')]
    ix=center[which]
    assert len(set(ix))==len(ix)
    order=ranks(p,ix,'118-cell/'+tag+'/'+name)
    cuts={m:np.zeros(n,int)for m in methods}
    for m in methods:cuts[m][which]=order[m]
    refpm=xy_shift(y[cells])*pm
    raw=np.full((n,5),-1,int);smooth=raw.copy();fresh=raw.copy()
    raw[valid]=p['raw'][center[valid]]
    smooth[valid]=p['filtered'][center[valid]]
    fresh[valid]=p['reselect'][center[valid]]
    rawok=accurate(raw,target0)
    # Preserve the individual links as well as the site set.
    store={}; flags={}
    for k,x,ii,tr in [('raw',A,raw,target0),('smooth',B,smooth,target1),('fresh',B,fresh,target1)]:
        flags[k]=accurate(ii,tr)
        has=(ii>=0).all(1)
        vals=np.full((n,2),np.nan)
        vals[has]=xy_shift(x[ii[has],:2])*pm
        store[k]=vals
    mapped=np.full(len(A),-1,int)
    keep=(ids>=0).all(1)
    mapped[ids[keep,0]]=ids[keep,1]
    linked=candidate&rawok&flags['smooth']&(mapped[np.maximum(raw,0)]==smooth).all(1)
    err={k:norm(v-refpm)for k,v in store.items()}
    normref=norm(refpm)
    nearest_ref=norm(y[cells[:,1:]]-y[cells[:,0],None,:]).argmin(1)
    refmate=target0[np.arange(n),1+nearest_ref]
    changed=rawok&(raw[:,1]!=refmate)
    shiftswitch=np.zeros(n,bool)
    shiftswitch[candidate]=smooth[candidate,1]!=fresh[candidate,1]
    # Compare distances only among the four retained identities. A tie is not a switch.
    changed_within=np.zeros(n,bool)
    changed_strict=np.zeros(n,bool)
    aa=raw[linked];bb=smooth[linked]
    dd=norm(B[bb[:,1:],:2]-B[bb[:,0],None,:2])
    d0=norm(A[aa[:,1:],:2]-A[aa[:,0],None,:2])
    changed_within[linked]=dd[:,0]>dd.min(1)+1.e-10
    changed_strict[linked]=(dd[:,0]>dd.min(1)+1.e-10)&(d0[:,1]>d0[:,0]+1.e-10)
    delta=norm(store['raw']-store['smooth'])
    assert np.all(np.abs(err['raw'][linked]-err['smooth'][linked])<=delta[linked]+1.e-8)
    # Replace the fourth corner with the fifth raw neighbour to test a wrong raw set.
    wrong=raw[which].copy()
    wrong[:,4]=p['fifth'][ix]
    placebo=accurate(wrong,target0[which])
    # Negative control restricted to exact raw sets, for which replacement must corrupt the membership.
    assert not np.any(placebo&rawok[which])
    baderr=norm(xy_shift(A[wrong,:2])*pm-refpm[which])
    false_low=np.zeros(n,bool);false_low[which]=rawok[which]&(baderr<=10.)
    data=[]
    for j in range(n):
        diag=('missing_center'if not valid[j]else 'no_link'if not candidate[j]else
              'wrong_raw_set'if not rawok[j]else 'filtered_assignment'if not linked[j]else
              'error_over_10'if err['smooth'][j]>10 else 'usable')
        r=dict(image=name,group=g,tag=tag,cell=int(rec['unit_rows'][j]),scale=round(pm,8),center=int(center[j]),
           nominated=int(valid[j]),candidate=int(candidate[j]),raw_ok=int(rawok[j]),exact=int(linked[j]),rebuilt_ok=int(flags['fresh'][j]),
           phase=diag,nearest_changed=int(changed[j]),smooth_switch=int(shiftswitch[j]),fifth_pass=int(false_low[j]),
           switch_within=int(changed_within[j]),strict_switch=int(changed_strict[j]),drift_pm=optional(delta[j]),
           ref_length=normref[j],ref_x=refpm[j,0],ref_y=refpm[j,1])
        for k,v in store.items():
            r[k+'_err']=optional(err[k][j])
            for ax,w in enumerate('xy'):r[k+'_'+w]=optional(v[j,ax])
        r.update({'rank_'+k:int(cuts[k][j])for k in methods})
        data.append(r)
    return data
def grouped(rows,tag,tol=10.,omit=None,coverage=50):
    subset=[d for d in rows if d['tag']==tag and d['image']!=omit]
    units=sorted({d['group']for d in subset})
    result=[]
    for group in units:
        all_g=[d for d in subset if d['group']==group]
        cases=[d for d in all_g if d['candidate']]
        size=Counter(d['image']for d in cases)
        cuts={k:(n*coverage+99)//100 for k,n in size.items()}
        budget=sum(cuts.values())
        success=lambda d:d['exact'] and d['smooth_err']<=tol
        v=dict(group=group,n=len(all_g),eligible=len(cases),budget=budget)
        for m in methods:
            take=[d for d in cases if d['rank_'+m]<=cuts[d['image']]]
            assert len(take)==budget
            v[m]=sum(success(d)for d in take)
            if m in ('combined','confidence','raw_conf'):
                v['before_'+m]=sum(d['raw_ok']and d['raw_err']<=tol for d in take)
                v['rebuild_'+m]=sum(d['rebuilt_ok']and d['fresh_err']<=tol for d in take)
        v['uniform']=sum(cuts[d['image']]/size[d['image']] for d in cases if success(d))
        v['oracle']=sum(min(cuts[f],sum(d['image']==f and success(d)for d in cases))for f in size)
        result.append(v)
    empty=[d['group']for d in result if not d['budget']]
    if len(empty)==len(result):return dict(active=0,empty=empty,table=result)
    rates={k:[100.*r[k]/r['budget']for r in result if r['budget']]for k in list(result[0])[4:]}
    gate=[m for m in methods if m!='combined']+['uniform']
    means={k:float(np.mean(z))for k,z in rates.items()}
    best=max(gate,key=means.get)
    drops={}
    active=[r['group']for r in result if r['budget']]
    if len(active)>1:
        for i,k in enumerate(active):
            average=lambda m:float(np.delete(rates[m],i).mean())
            drops[k]=average('combined')-max(average(m)for m in gate)
    diff=np.subtract(rates['combined'],rates[best])
    return dict(active=len(active),empty=empty,means=means,best=best,delta=means['combined']-means[best],
        wins=int(sum(diff>0)),losses=int(sum(diff<0)),leave_one_out=drops,table=result,
        gap_to_ceiling=means['oracle']-means[best])
def summary(d):
    cnt=Counter(r['phase'] for r in d)
    data={n:cnt[n] for n in ('missing_center','no_link','wrong_raw_set','filtered_assignment','error_over_10','usable')}
    exact=[r for r in d if r['exact']]
    complete=[r for r in d if r['candidate']]
    data.update(n=len(d),linked=len(complete),exact=len(exact),raw_ok=sum(r['raw_ok']for r in d),
          before=sum(r['raw_ok']and r['raw_err']<=10 for r in d),
          raw_changed=sum(r['nearest_changed']for r in d),
          switched=sum(r['smooth_switch']for r in exact),
          switch_and_usable=sum(r['smooth_switch']and r['smooth_err']<=10 for r in exact),
          switched_within=sum(r['strict_switch']for r in exact),
          within_pass=sum(r['strict_switch']and r['smooth_err']<=10 for r in exact),
          within_pass_both=sum(r['strict_switch']and max(r['smooth_err'],r['raw_err'])<=10 for r in exact),
          within_nochange_fail=sum((not r['switch_within']) and r['smooth_err']>10 for r in exact),
          false_low=sum(not r['exact']and r['smooth_err']<=10 for r in complete),
          fifth_pass=sum(r['fifth_pass']for r in d),
          fifth_denom=sum(r['raw_ok']for r in complete),
          rebuilt=sum(r['rebuilt_ok']and r['fresh_err']<=10 for r in d))
    if exact:
        data['before_median_pm']=float(np.median([r['raw_err']for r in exact]))
        data['after_median_pm']=float(np.median([r['smooth_err']for r in exact]))
        data['median_change_pm']=float(np.median([r['smooth_err']-r['raw_err']for r in exact]))
    return data
def window_summary(batch):
    from statistics import mean
    groups={}
    for name in sorted(set(a['image']for a in batch)):
        rows=[a for a in batch if a['image']==name and a['candidate']]
        if not rows:continue
        n=(len(rows)+1)//2
        rates={m:100*sum(r['rank_'+m]<=n and r['phase']=='usable'for r in rows)/n for m in methods}
        rates['uniform']=100*sum(r['phase']=='usable'for r in rows)/len(rows)
        groups.setdefault(rows[0]['group'],[]).append(rates)
    if not groups:return {}
    av={m:mean(mean(f[m]for f in x)for x in groups.values())for m in methods+['uniform']}
    peak=max(v for k,v in av.items()if k!='combined')
    return dict(means=av,delta=av['combined']-peak)
def main():
    key=lock();started=now()
    seal=get(out/'seal.json')
    assert started>=seal['at'] and key==seal['lock']and len(seal['predictions'])==26
    for f,h in seal['predictions'].items():assert H(out/f)==h
    cells=get(here/'cells.json')
    records=get(base/'index.json')
    ref=npz(base/'reference.npz')
    from corner import identify,analyze
    allrows=[];report={};field=[];direct=[]
    for tag in ('unet','starter'):
        dat=npz(base/(tag+'.npz'));lab=npz(base/(tag+'-assign.npz'))
        batch=[]
        for i,(meta,rec) in enumerate(zip(records,cells,strict=True)):
            assert meta['image_id']==rec['image_id'] and meta['group_id']==rec['group']
            name=rec['image_id']
            pred=npz(out/(tag+'-'+name+'.npz'))
            A=block(dat,'raw',i,'r');B=block(dat,'sm',i,'b')
            y=block(ref,'values',i);ids=block(lab,'values',i).astype(int)
            assert len(y)==len(ids)
            rows=evaluate(rec,tag,pred,A,B,y,ids)
            direct.extend(identify(rec,tag,pred,A,B,y,ids))
            batch.extend(rows)
            field.append(dict(tag=tag,image=name,group=rec['group'],**summary(rows)))
        allrows.extend(batch)
        report[tag]=dict(summary=summary(batch),windows=window_summary(batch),primary=grouped(batch,tag),omit_coarse=grouped(batch,tag,omit='sm_7_0'),
                         pm5=grouped(batch,tag,5.),pm20=grouped(batch,tag,20.),
                         quarter=grouped(batch,tag,coverage=25),three_quarter=grouped(batch,tag,coverage=75),
                         full=grouped(batch,tag,coverage=100))
    analyze(direct)
    from arms import arms
    arms()
    table(out/'cells.csv',allrows)
    save(out/'fields.json',field)
    save(out/'analysis.json',report)
    save(out/'scored.json',dict(at=now(),started=started,lock=key,seal=H(out/'seal.json'),
         files={n:H(out/n)for n in ('cells.csv','fields.json','analysis.json','starter-arms.csv','unet-arms.csv','per-read.csv','per-read.json')}))
if __name__=='__main__':main()

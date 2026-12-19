"""Descriptive matched and full comparisons, without imputing an I-V point."""
import csv, gzip
import numpy as np
from measure import controls,save

def floats(rows,key):
    return np.array([float(r[key] or 'nan') for r in rows]).reshape(-1,2)

def run():
    with open('links.csv') as f: allrows=list(csv.DictReader(f))
    out=[]; prices=[]; omissions=[]; effects=[]
    # Circular blocks of five settings, both tracks together, 5000 resamples.
    rng=np.random.default_rng(31241)
    idx=((rng.integers(41,size=(5000,9,1))+np.arange(5))%41).reshape(5000,45)[:,:41]
    bootstrap=np.array([np.bincount(i,minlength=41) for i in idx])
    for ch in ['trace','return_fixed','return_refit']:
        rows=[r for r in allrows if r['channel']==ch]
        a=floats(rows,'auto_loss')
        obs=np.isfinite(a)
        assert np.array_equal(obs,floats(rows,'accepted').astype(bool))
        shared=floats(rows,'old_shared').astype(bool)
        x={k:floats(rows,k) for k in controls}
        raw=floats(rows,'raw_fallback')
        ass=floats(rows,'assignment_fallback')
        assert np.array_equal(raw,np.where(obs,a,x['raw']))
        assert np.array_equal(ass,np.where(obs,a,x['assignment']))
        for tag,mask,c in [('matched',obs,a),('full_raw',np.ones_like(obs),raw),('full_assignment',np.ones_like(obs),ass),
                    ('matched_old_shared',obs&shared,a),('full_old_shared',shared,raw)]:
            for track in ('both','0','1'):
                take=mask.copy()
                if track!='both':take[:,1-int(track)]=False
                if not take.any(): continue
                count=bootstrap@take.sum(1)
                base=dict(channel=ch,support=tag,track=track,n=int(take.sum()),
                    accepted=int((obs&take).sum()),mae=float(c[take].mean()))
                for name,b in x.items():
                    delta=c-b
                    observed=delta[take]
                    sums=bootstrap@np.where(take,delta,0).sum(1)
                    lo,hi=np.percentile(sums[count>0]/count[count>0],[2.5,97.5])
                    row=dict(**base,control=name,control_mae=b[take].mean(),difference=observed.mean(),
                             lo=lo,hi=hi,wins=int((observed<-1e-8).sum()),losses=int((observed>1e-8).sum()),
                             ties=int((abs(observed)<=1e-8).sum()))
                    out.append(row)
                    if track=='both' and tag in ('matched','full_raw'):
                        print(ch,tag,name,base['n'],*[f'{s:.6f}' for s in (base['mae'],row['control_mae'],row['difference'],lo,hi)])
                if tag not in ('matched','full_raw','full_assignment'):continue
                # Every nonempty contiguous removal that leaves observations.
                sums=np.vstack((np.zeros(6), np.column_stack([take.sum(1),(take&obs).sum(1)]+
                       [np.where(take,u,0).sum(1) for u in (c,*x.values())]).cumsum(0)))
                for width in range(1,len(a)):
                    for start in range(42-width):
                        v=sums[-1]-(sums[start+width]-sums[start])
                        if v[0]==0:continue
                        losses=v[2:]/v[0]
                        record=dict(channel=ch,support=tag,track=track,width=width,
                          high=(20-start)/10,low=(21-start-width)/10,n=int(v[0]),accepted=int(v[1]),mae=losses[0])
                        for name,loss in zip(controls,losses[1:]):
                            record[name]=loss
                            record['delta_'+name]=losses[0]-loss
                        omissions.append(record)
        for rate in (0.,.005,.01,.025,.05,.1,.2):
            prices.append(dict(channel=ch,penalty_nA=rate,rejections=int((~obs).sum()),
                  penalized_mae=np.where(obs,a,rate).mean(),
                  **{'break_even_'+key:(v.sum()-np.nansum(a))/(~obs).sum() for key,v in x.items()}))
        for j,k in np.ndindex(*a.shape):
            if obs[j,k]:
                effects.append(dict(channel=ch,track=k,V=(20-j)/10,mae=a[j,k],**{'delta_'+name:a[j,k]-v[j,k] for name,v in x.items()}))
    save('scores.csv',out)
    save('rejection_costs.csv',prices)
    save('effects.csv',effects)
    with gzip.open('omissions.csv.gz','wt') as f:
        w=csv.DictWriter(f,fieldnames=omissions[0]);w.writeheader();w.writerows(omissions)
    flagged=[r for r in omissions if r['width']==2 and r['high']==1.9 and r['track']=='both']
    save('omit_1.8_1.9.csv',flagged)
    compact=[]
    for ch in ('trace','return_fixed','return_refit'):
        for support in ('matched','full_raw','full_assignment'):
            for track in ('both','0','1'):
                group=[r for r in omissions if r['channel']==ch and r['support']==support and r['track']==track]
                for width in (1,2,3,5,8,10):
                    rows=[r for r in group if r['width']==width]
                    for name in controls:
                        key='delta_'+name
                        best=min(rows,key=lambda r:r[key])
                        worst=max(rows,key=lambda r:r[key])
                        compact.append(dict(channel=ch,support=support,track=track,width=width,control=name,n=len(rows),
                            wins=sum(r[key]<-1e-8 for r in rows),losses=sum(r[key]>1e-8 for r in rows),
                            lowest_delta=best[key],omit_high_at_lowest=best['high'],highest_delta=worst[key],omit_high_at_highest=worst['high']))
    save('omission_summary.csv',compact)
    print('omissions',len(omissions))
if __name__=='__main__':run()

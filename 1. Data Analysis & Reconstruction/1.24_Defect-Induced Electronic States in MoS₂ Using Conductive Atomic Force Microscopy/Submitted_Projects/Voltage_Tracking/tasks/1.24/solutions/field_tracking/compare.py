"""Paired effects, clustered uncertainty, contiguous omission and replay checks."""
import numpy as np
import csv,sys,json
from measure import write_csv
from pathlib import Path
CANDIDATES=['fusion','forward','reverse','rigid']
CONTROLS=['raw','phase','bounded','local','assignment']
MASKS=['full','native','local','assignment','same','candidate','shared','usable','shared_usable']

def read(file):
    return list(csv.DictReader(open(file)))
def verify_archive(links,a,b):
    old=read(Path(b)/'links.csv')
    oldphase=read(Path(a)/'full/full_losses.csv')
    assert len(links)==len(old)==len(oldphase)==82
    maxdiff={m:0 for m in CONTROLS}
    for l,r,p in zip(links,old,oldphase):
        for f in ('first','track','V'): assert float(l[f])==float(r[f])==float(p[f])
        for m in CONTROLS:
            if m=='phase' and not int(l['native']): continue
            e=float((p if m in ('phase','bounded') else r)[m+'_error'])
            maxdiff[m]=max(maxdiff[m],abs(float(l['trace_'+m])-e))
        assert int(l['local'])==(r['fixed']=='True') and int(l['assignment'])==(r['accepted']=='True')
    print('max absolute baseline discrepancies',maxdiff)
    assert max(maxdiff.values())<1.e-5
    Path('replay.json').write_text(json.dumps(maxdiff,indent=2))

def bootstrap():
    rng=np.random.default_rng(20261216)
    indices=((rng.integers(0,41,(5000,9,1))+np.arange(5))%41).reshape(5000,-1)[:,:41]
    return np.array([np.bincount(i,minlength=41) for i in indices],dtype=float)
def mat(links,key):
    return np.array([float(row[key]) for row in links],float).reshape(41,2)
def run(links):
    B=bootstrap()
    table=[]; omissions=[]; scores=[]
    # Intervals resample the same paired voltage blocks for both tracks and all methods.
    for ch in ['trace','return']:
        err={m:mat(links,ch+'_'+m) for m in CONTROLS+CANDIDATES+['assignment_reverse']}
        for mask in MASKS:
            for track in ('both','0','1'):
                selected=mat(links,mask).astype(bool)
                if track!='both': selected[:,1-int(track)]=False
                n=selected.sum()
                if not n: continue
                den=B@selected.sum(1)
                keys=dict(channel=ch,mask=mask,track=track,n=int(n))
                for m,loss in err.items():
                    scores.append(dict(**keys,method=m,mae=loss[selected].mean(),median=np.median(loss[selected]),
                                  max=loss[selected].max(),passing=int((mat(links,ch+'_'+m+'_pass')*selected).sum())))
                for cand in CANDIDATES:
                    for m in CONTROLS:
                        delta=err[cand]-err[m]
                        d=delta[selected]
                        weighted=(delta*selected).sum(1)
                        means=(B@weighted)[den>0]/den[den>0]
                        lo,hi=np.quantile(means,[.025,.975])
                        k=np.unravel_index(np.argmax(np.where(selected,delta,-np.inf)),selected.shape)
                        item=dict(**keys,method=cand,control=m,mae=err[cand][selected].mean(),baseline=err[m][selected].mean(),
                                  delta=d.mean(),lo=lo,hi=hi,bootstrap_n=len(means),wins=int((d< -1e-8).sum()),
                                  losses=int((d>1e-8).sum()),ties=int((abs(d)<=1e-8).sum()),
                                  worst_V=(20-k[0])/10,worst_track=k[1],worst_delta=d.max())
                        if mask in ('full','same','shared_usable') and cand=='fusion':
                            cs=np.r_[0,np.cumsum(weighted)]
                            counts=np.r_[0,np.cumsum(selected.sum(1))]
                            for width in (1,2,3,4,5,8,10):
                                left=n-(counts[width:]-counts[:-width])
                                rem=cs[-1]-(cs[width:]-cs[:-width])
                                valid=left>0
                                values=rem[valid]/left[valid]
                                if len(values):
                                    item['worst_drop_'+str(width)]=values.max()
                                    item['nonwin_drop_'+str(width)]=int((values>=0).sum())
                                for j in np.flatnonzero(valid):
                                    omissions.append(dict(**keys,method=cand,control=m,width=width,
                                             high=(20-j)/10,low=(21-j-width)/10,remaining=left[j],delta=rem[j]/left[j]))
                        table.append(item)
    for row in table:
        for key in table[0]:row.setdefault(key,'')
    write_csv('effects.csv',table)
    write_csv('omissions.csv',omissions)
    write_csv('scores.csv',scores)
    for r in table:
        if r['method']=='fusion' and r['mask'] in ('full','same') and r['track']=='both':
            print(r['channel'],r['mask'],r['n'],r['control'],*(round(r[f],7) for f in ('mae','baseline','delta','lo','hi')),
                  r['wins'],r['losses'],r['ties'])
if __name__=='__main__':
    links=read('links.csv')
    verify_archive(links,*sys.argv[1:])
    run(links)


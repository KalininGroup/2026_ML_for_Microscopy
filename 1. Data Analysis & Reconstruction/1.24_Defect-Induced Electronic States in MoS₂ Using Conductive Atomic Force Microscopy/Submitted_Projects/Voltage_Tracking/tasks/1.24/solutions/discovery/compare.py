"""Descriptive comparison only. Run after freezing the model on the mini."""
from pathlib import Path
import csv, hashlib, os
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from candidate import predict

def check(path,h):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h,path

def save(name,rows):
    with open(name,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def photometry(trace,p):
    grid=np.mgrid[-20:21,-20:21]
    r=np.hypot(*grid)
    disk=r<=5
    ring=(r>=12)&(r<=20)
    support=np.concatenate([grid[:,disk],grid[:,ring]],axis=1)
    nd=disk.sum()
    readings=[]
    for a,q in zip(trace,p):
        samples=map_coordinates(a,np.moveaxis(q[:,:,None]+support,1,0),order=1,mode='nearest')
        readings.append([samples[:,:nd].mean(-1),samples[:,nd:].mean(-1)])
    disk,bg=np.array(readings).transpose(1,0,2)
    return disk,bg,disk-bg

def main():
    old=Path(os.environ['OLD'])
    check(old/'trace.npy','012eda664c7c5e2414f8f154e16e13179d912fcc3da951bad561dd3b8352aca6')
    check(old/'inputs.sha256','957579d777c5bc80fe7f0c134f413f344738692e2a6befac6980e73a2f0e85e3')
    check(Path('candidate.py'),Path('READY').read_text().split()[0])
    trace=np.load(old/'trace.npy',mmap_mode='r')
    yx,valid=predict(trace)
    np.savez_compressed('positions.npz',yx=yx,valid=valid)
    print('inferred',yx.shape,'positions',valid.sum(0),flush=True)

    # All archive inputs below are evaluation only.
    check(old/'motion.npz','b11b94de23a0599aef254b5b41c3b927140b93b6d279725bf3dac9c850bc5fd9')
    check(old/'links.csv','bb05f5b10b9d2a8353a3613c09cfdf98c4e8f04638db50c45d6432b05a5df9d0')
    prior=np.load(old/'motion.npz')
    archive=list(csv.DictReader((old/'links.csv').open()))
    ref=prior['raw'][0]
    n,m=prior['raw'].shape[:2]
    assert len(archive)==m*n//2
    assert [(int(a['first']),int(a['track'])) for a in archive]==[(24+2*j,k) for j,k in np.ndindex(n//2,m)]
    med=np.nanmedian(yx,axis=0)
    d=cdist(ref,med)
    I,J=linear_sum_assignment(np.where(d<=20,d,1e6))
    mapping={i:j for i,j in zip(I,J) if d[i,j]<=20}
    print('reference -> proposed',[(int(i),int(j),round(d[i,j],3)) for i,j in mapping.items()])
    print('extra',sorted(set(range(len(med)))-set(mapping.values())),'missed',sorted(set(range(m))-set(mapping)))
    proposed=np.full((n,m,2),np.nan)
    for i,j in mapping.items():
        proposed[:,i]=yx[:,j]
    observed=np.isfinite(proposed).all(-1)
    fits=((proposed>=20)&(proposed<=235)).all(-1)
    accepted=(observed&fits).reshape(n//2,2,m).all(1)
    fallback=np.where(np.repeat(accepted,2,axis=0)[:,:,None],proposed,prior['raw'])
    methods={'assignment':prior['assignment'],'raw':prior['raw'],'local':prior['local'],'discovery_or_raw':fallback}
    err={}
    for name,p in methods.items():
        disk,bg,c=photometry(trace,p)
        err[name]=abs(c[::2]-c[1::2])
        if name!='discovery_or_raw':
            archived=np.array([float(a['trace_'+name]) for a in archive]).reshape(n//2,m)
            np.testing.assert_array_equal(err[name],archived)
    assert np.array_equal(err['raw'][~accepted],err['discovery_or_raw'][~accepted])
    old_mask=lambda key:np.array([a[key]=='1' for a in archive]).reshape(n//2,m)
    shared=old_mask('same')
    old_usable=old_mask('usable')
    print('accepted',accepted.sum(0),'of',n//2,'old usable overlap', (accepted&old_usable).sum(0))
    rows=[]
    for j,k in np.ndindex(accepted.shape):
        a=archive[j*m+k]
        use=bool(accepted[j,k])
        row=dict(first=a['first'],V=a['V'],track=k,proposed=mapping.get(k,''),accepted=int(use),
                 reason='' if use else ('no_pair' if not observed[2*j:2*j+2,k].all() else 'edge'),
                 prior_shared=int(shared[j,k]),prior_usable=int(old_usable[j,k]))
        for s in range(2):
            h=2*j+s
            for key,arr in [('y',proposed[:,:,0]),('x',proposed[:,:,1]),('disk',disk),('background',bg),('contrast',c)]:
                row[key+str(s)]=float(arr[h,k]) if use else ''
        row['discovery']=float(err['discovery_or_raw'][j,k]) if use else ''
        row.update({name:float(e[j,k]) for name,e in err.items()})
        rows.append(row)
    save('links.csv',rows)
    summary=[]
    masks={'accepted':accepted,'shared_accepted':shared&accepted,'prior_usable_accepted':old_usable&accepted,
           'rejected':~accepted,'all':np.ones_like(accepted),'prior_shared':shared,'prior_usable':old_usable}
    for key,mask in masks.items():
        if not mask.any(): continue
        row=dict(support=key,n=int(mask.sum()),rejected=int((mask&~accepted).sum()))
        row.update({name:round(float(e[mask].mean(dtype=float)),8) for name,e in err.items()})
        print(row)
        summary.append(row)
    save('scores.csv',summary)
    # Archived return channel carries shared artifacts. Diagnostic only.
    marks=prior['marks']
    strong=abs(marks[:,:,2])>=5
    ok=strong&np.repeat(accepted,2,axis=0)
    print('return landmarks',strong.sum(),'accepted',ok.sum())
    diag=[]
    for name,p in [*list(methods.items())[:3],('discovery',proposed)]:
        r=np.linalg.norm(p-marks[:,:,:2],axis=2)
        row=dict(method=name,strong=int(strong.sum()),matched_n=int(ok.sum()),
                 matched_within4=int((r[ok]<=4).sum()),median_matched_px=round(float(np.median(r[ok])),4),
                 full_within4=int((r[strong]<=4).sum()))
        print(row)
        diag.append(row)
    save('landmarks.csv',diag)
    out=[]
    for name,control in list(err.items())[:3]:
        delta=err['discovery_or_raw'].astype(float)-control
        for key in ['accepted','all']:
            mask=masks[key]
            diff=delta[mask]
            omissions=[]
            for j in range(len(mask)-1):
                subset=mask.copy()
                subset[j:j+2]=False
                omissions.append(delta[subset].mean())
            row=dict(control=name,support=key,n=len(diff),mean_delta=round(float(diff.mean()),8),
                    wins=int((diff<0).sum()),losses=int((diff>0).sum()),ties=int((diff==0).sum()),
                    omit_two_min=round(float(min(omissions)),8),omit_two_max=round(float(max(omissions)),8))
            print(row)
            out.append(row)
    save('effects.csv',out)
if __name__=='__main__': main()

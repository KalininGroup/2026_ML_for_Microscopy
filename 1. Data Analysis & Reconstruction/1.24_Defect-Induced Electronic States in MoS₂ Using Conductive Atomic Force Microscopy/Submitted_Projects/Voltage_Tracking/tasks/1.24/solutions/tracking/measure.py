"""Evaluate the frozen tracker on allowlisted first-field arrays only, in nA."""
import csv, os, hashlib, json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
import candidate

P = Path(os.environ["PRIOR"])
controls = ['assignment','raw','local']

def save(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def read(name):
    with (P/name).open() as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def association(a,b):
    # Rows of a (historical or trace reference) to columns of b, by geometry.
    costs=np.full((a.shape[1],b.shape[1]+a.shape[1]),15.)
    for j,k in np.ndindex(a.shape[1],b.shape[1]):
        d=np.linalg.norm(a[:,j]-b[:,k],axis=-1)
        if np.isfinite(d).sum()>=2:
            costs[j,k]=np.nanmedian(d)
    return {i:j for i,j in zip(*linear_sum_assignment(costs)) if costs[i,j]<15}

def readings(data,pos):
    g=np.mgrid[-20:21,-20:21]
    radius=np.hypot(*g)
    disk=radius<=5
    rim=(radius>=12)&(radius<=20)
    grid=np.concatenate([g[:,disk],g[:,rim]],axis=1)
    out=np.full((*pos.shape[:2],3),np.nan)
    for i,k in np.ndindex(*pos.shape[:2]):
        p=pos[i,k]
        if not ((p>=20)&(p<=235)).all():continue
        samples=map_coordinates(data[i],p[:,None]+grid,order=1,mode='nearest')
        a=samples[:disk.sum()].mean()
        b=samples[disk.sum():].mean()
        out[i,k]=a,b,a-b
    return out

def value(a):
    return float(a) if np.isfinite(a) else ''

def ivrows(channel,p,m,extra,photo,match):
    out=[]
    reverse={v:k for k,v in match.items()}
    for k in range(m.shape[1]):
        run=0
        prev=False
        for t in range(0,len(p),2):
            s=slice(t,t+2)
            accepted=np.isfinite(photo[s,k]).all()
            why='observed' if accepted else ('edge' if m[s,k].all() else 'one_repeat' if m[s,k].any() else 'absent')
            if accepted and not prev:run+=1
            prev=accepted
            r=dict(channel=channel,track=k,legacy=reverse.get(k,''),first=t+24,V=(20-t//2)/10,
                   accepted=int(accepted),segment=run if accepted else '',status=why,
                   repeat_distance_px=value(np.linalg.norm(p[t,k]-p[t+1,k])))
            for u,tag in enumerate('ab'):
                r['y_'+tag]=value(p[t+u,k,0])
                r['x_'+tag]=value(p[t+u,k,1])
                r['signed_strength_'+tag]=value(extra['z'][t+u,k]) if m[t+u,k] else ''
            for j,label in enumerate(['disk','background','contrast']):
                a,b=photo[s,k,j]
                for tag,v in zip(['a','b','mean','half_range'],[a,b,(a+b)/2,abs(a-b)/2]):
                    r[label+'_'+tag]=value(v) if accepted else ''
            out.append(r)
    return out

def run():
    assert sha('candidate.py')==Path('READY').read_text().split()[0]
    assert sha(P/'trace.npy')=='012eda664c7c5e2414f8f154e16e13179d912fcc3da951bad561dd3b8352aca6'
    assert sha(P/'field.npy')=='93d1a62530748fad859945af074c3600e7bbf9000d5ec53295fa93f1d04f4369'
    assert sha(P/'inputs.sha256')=='957579d777c5bc80fe7f0c134f413f344738692e2a6befac6980e73a2f0e85e3'
    data=np.load(P/'field.npy',mmap_mode='r')
    trace=np.load(P/'trace.npy')
    assert np.array_equal(trace,data[:,6])
    ret=np.ascontiguousarray(data[:,7])
    results={'trace':candidate.analyze(trace),'return_refit':candidate.analyze(ret)}
    results['return_fixed']=results['trace']
    ref=read('links.csv')
    rref=read('return_links.csv')
    assert [(int(r['first']),int(r['track'])) for r in ref]==[(int(r['first']),int(r['track'])) for r in rref]==[(t,k) for t in range(24,106,2) for k in range(2)]
    prior=np.full((len(trace),2,2),np.nan)
    for row in read('coordinates.csv'):
        if row['method']=='raw':
            prior[int(row['scan'])-24,int(row['track'])]=float(row['y']),float(row['x'])
    assert np.isfinite(prior).all()
    links=[]; iv=[]; drifts=[]; positions=[]; meta={}
    for channel in ['trace','return_fixed','return_refit']:
        p,m,e=results[channel]
        match=association(prior,p)
        photo=readings(trace if channel=='trace' else ret,p)
        iv.extend(ivrows(channel,p,m,e,photo,match))
        print(channel,'observations',m.sum(0),'pairs',(m[::2]&m[1::2]).sum(0),'legacy to new',match)
        meta[channel]=dict(legacy_to_candidate={str(int(k)):int(v) for k,v in match.items()},
                           nobs=m.sum(0).tolist(),pairs=(m[::2]&m[1::2]).sum(0).tolist())
        if channel!='return_fixed':
            for j,(shift,score,prom,votes,ok) in enumerate(e['drift']):
                drifts.append(dict(channel=channel,scan=25+j,dy=shift[0],dx=shift[1],score=score,
                                   prominence=prom,votes=votes,accepted=int(ok)))
        for j,(r,u) in enumerate(zip(ref,rref)):
            t=int(r['first'])-24
            k=int(r['track'])
            v=match.get(k)
            a,b=photo[t:t+2,v,2] if v is not None else (np.nan,np.nan)
            ok=np.isfinite(a+b)
            row=dict(channel=channel,first=t+24,V=r['V'],track=k,auto=v if v is not None else '',
                     accepted=int(ok),old_shared=int(r['same']),old_usable=int(r['usable']),
                     auto_a=value(a) if ok else '',auto_b=value(b) if ok else '',auto_loss=value(abs(a-b)) if ok else '')
            for name in controls:
                if channel=='return_refit':
                    x,y=(float(u[name+'_delta'+str(z)]) for z in range(2))
                    loss=float(u[name])
                else:
                    tag=('trace_' if channel=='trace' else 'return_')+name
                    x,y=float(r[tag+'_a']),float(r[tag+'_b'])
                    loss=float(r[tag])
                assert abs(abs(x-y)-loss)<1e-5
                row[name+'_a'],row[name+'_b'],row[name]=x,y,abs(x-y)
            row['raw_fallback']=row['auto_loss'] if ok else row['raw']
            row['assignment_fallback']=row['auto_loss'] if ok else row['assignment']
            links.append(row)
    p,m,e=results['trace']
    q,n,f=results['return_refit']
    fit=association(p,q)
    for k in range(m.shape[1]):
        j=fit.get(k)
        both=m[:,k]&n[:,j] if j is not None else np.zeros(len(m),bool)
        d=np.linalg.norm(p[:,k]-q[:,j],axis=1) if j is not None else np.full(len(m),np.nan)
        print('trace/return',k,j,'within4',sum(d<=4),'/',sum(both),'median',np.nanmedian(d) if both.any() else None)
        for t in range(len(p)):
            positions.append(dict(scan=t+24,V=(20-t//2)/10,trace_id=k,return_id=j if j is not None else '',
                trace_valid=int(m[t,k]),return_valid=int(n[t,j]) if j is not None else 0,
                both=int(both[t]),distance_px=value(d[t]),
                same_sign=int(np.sign(e['z'][t,k])==np.sign(f['z'][t,j])) if both[t] else ''))
    for name,rows in [('links.csv',links),('iv.csv',iv),('drift.csv',drifts),('crosscheck.csv',positions)]:
        save(name,rows)
    Path('matches.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':run()

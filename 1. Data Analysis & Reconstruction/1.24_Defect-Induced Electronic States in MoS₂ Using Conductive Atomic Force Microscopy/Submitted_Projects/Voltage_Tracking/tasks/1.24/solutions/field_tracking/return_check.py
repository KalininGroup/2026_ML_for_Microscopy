"""Supplementary refit on the physical return pass with unchanged coordinates of reference seeds."""
import numpy as np
from models import predict,P,norm
from measure import assess,paired,write_csv
from compare import read,mat,bootstrap,CONTROLS,CANDIDATES
from pathlib import Path
import json

def run():
    data=np.load('field.npy',mmap_mode='r')
    traces=np.load('motion.npz')
    ret=np.ascontiguousarray(data[:,7])
    pred,obs,both,bad=predict(ret)
    links=read('links.csv')
    masks={k:mat(links,k).astype(bool) for k in ['full','same','usable']}
    methods=CONTROLS+CANDIDATES+['assignment_reverse']
    results={k:assess(ret,v,bad if k in ['bounded','local'] else np.zeros(len(ret),bool)) for k,v in pred.items()}
    native=np.logical_and.reduce([~v['flags']['unsupported'] for v in results.values()])
    masks['return_native']=native
    masks['both_native']=native&mat(links,'native').astype(bool)
    cycle=norm(pred['fusion']-traces['fusion'])
    # Pre-return eligibility uses trace evidence alone, avoids conditioning on return distance.
    trace_obs=traces['obs']
    supported=((trace_obs[:,:,2]>=5)&(trace_obs[:,:,4]<.8)).all(1)&(trace_obs[:,0,3]==trace_obs[:,1,3])&(norm(trace_obs[:,0,:2]-trace_obs[:,1,:2])<=6)
    mask=np.broadcast_to(supported[:,None],cycle.shape)&(traces['cycle']<=2)
    masks['trace_geometry']=paired(mask).all(0)
    B=bootstrap()
    table=[]; details=[]; omissions=[]
    for j,k in np.ndindex(41,2):
        r=dict(first=24+j*2,V=(20-j)/10,track=k,**{name:int(m[j,k]) for name,m in masks.items()})
        for method in methods:
            z=results[method]
            r[method]=float(z['error'][j,k])
            r[method+'_valid']=int(not z['flags']['unsupported'][j,k])
            for i in [0,1]:
                r[method+'_delta'+str(i)]=float(z['contrast'][j*2+i,k])
                r[method+'_yx'+str(i)]=json.dumps(pred[method][j*2+i,k].tolist())
        details.append(r)
    for name,m in masks.items():
        for track in ('both','0','1'):
            sel=m.copy()
            if track!='both':sel[:,1-int(track)]=False
            for method in methods:
                e=results[method]['error']
                d=results['fusion']['error'].astype(float)-e
                count=B@sel.sum(1)
                vals=(B@(d*sel).sum(1))[count>0]/count[count>0]
                lo,hi=np.quantile(vals,[.025,.975])
                row=dict(mask=name,track=track,n=int(sel.sum()),method=method,mae=float(np.mean(e[sel],dtype=float)),
                         fusion_minus=float(d[sel].mean()),lo=lo,hi=hi,wins=int((d[sel]<-1e-8).sum()),losses=int((d[sel]>1e-8).sum()))
                table.append(row)
                if name in ('full','same') and method in CONTROLS:
                    for w in [1,2,3,4,5,8,10]:
                        for j in range(42-w):
                            keep=sel.copy();keep[j:j+w]=False
                            if keep.any():
                                omissions.append(dict(mask=name,track=track,method=method,width=w,high=(20-j)/10,
                                              low=(21-j-w)/10,remaining=int(keep.sum()),delta=d[keep].mean()))
    print('native',native.sum(),'fit gap against physical return, screened on trace only',mask.sum(),
          np.median(cycle[mask]),(cycle[mask]<=4).sum())
    for r in table:
        if r['mask'] in ('full','same') and r['track']=='both':print(r['mask'],r['method'],r['mae'],r['lo'],r['hi'])
    write_csv('return_scores.csv',table)
    write_csv('return_links.csv',details)
    write_csv('return_omissions.csv',omissions)
    np.savez_compressed('return_motion.npz',**pred,geometry=mask)
    Path('return_check.json').write_text(json.dumps(dict(n=int(mask.sum()),median=float(np.median(cycle[mask])),
       within4=int((cycle[mask]<=4).sum()),native=int(native.sum())),indent=2))
if __name__=='__main__':run()

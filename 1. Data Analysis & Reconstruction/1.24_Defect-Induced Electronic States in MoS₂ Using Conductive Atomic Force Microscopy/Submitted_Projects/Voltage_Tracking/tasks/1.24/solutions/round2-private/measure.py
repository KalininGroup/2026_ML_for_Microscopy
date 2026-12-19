"""Sample at native detector coordinates. Never measure aligned display maps."""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates,shift
import csv,itertools

grid=np.mgrid[-20:21,-20:21]
radius=np.hypot(*grid)
regions=(grid[:,radius<=5],grid[:,(radius>=12)&(radius<=20)])

def read(frame,p):
    if not np.all((20<=p)&(p<=235)):
        raise ValueError('incomplete aperture')
    a,b=[map_coordinates(frame,p[:,None]+region,order=1,mode='nearest').mean() for region in regions]
    return np.array([a,b,a-b],float)


def table(file,rows):
    if not rows:
        file.write_text('')
        return
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def export(out,field,scans,pred,maps=True):
    pos,ap,z,d,why=[pred[k] for k in ('pos','aperture','z','shift','reason')]
    rows=[]
    for k in range(pos.shape[1]):
        segment=0
        prev=None
        for t in range(len(scans)//2):
            u=slice(2*t,2*t+2)
            loc=pos[u,k]
            site=ap[u,k]
            good=np.isfinite(site).all()
            supported=np.isfinite(loc).all()
            first=int(scans[2*t])
            if good:
                if prev is None or first!=prev[0]+2 or np.linalg.norm(loc[0]-prev[1])>6:
                    segment+=1
                prev=first,loc[1]
            for ch,name in [(6,'trace'),(7,'retrace')]:
                row=dict(track=k,first=first,V=(64-first)/20,direction=name,
                         status=why[t,k],localized=int(supported),usable=int(good),
                         segment=segment if good else '',flag='abstain')
                for i,suffix in enumerate('ab'):
                    for pair,label in [(loc,'loc'),(site,'ap')]:
                        if np.isfinite(pair[i]).all():
                            for axis,value in zip('yx',pair[i]):
                                row[f'{label}_{axis}_{suffix}']=value
                    row['strength_'+suffix]=z[2*t+i,k]
                if good:
                    vals=np.array([read(field[j-24,ch],p) for j,p in zip(scans[u],site)])
                    for (a,b),label in zip(vals.T,['disk','background','contrast']):
                        for key,val in zip(('a','b','mean','half_range'),(a,b,(a+b)/2,abs(a-b)/2)):
                            row[f'{label}_{key}']=val
                    a,b=vals[:,2]
                    row['flag']='weak or unstable' if a*b<=0 or abs(a-b)>=min(abs(a),abs(b)) else 'repeat supported'
                rows.append(row)
    table(out/'iv.csv',rows)
    ranges=[]
    for name in ('trace','retrace'):
        group=lambda r:(r['track'],r['segment'],r['status'],r['flag'],r['first']//2)
        selected=[r for r in rows if r['direction']==name]
        for _,chunk in itertools.groupby(enumerate(selected),lambda x:(*group(x[1])[:-1],x[1]['first']//2-x[0])):
            group_rows=[r for _,r in chunk]
            r=group_rows[0]
            ranges.append(dict(track=r['track'],direction=name,segment=r['segment'],status=r['status'],
                               flag=r['flag'],from_V=r['V'],to_V=group_rows[-1]['V'],pairs=len(group_rows)))
    table(out/'ranges.csv',ranges)
    drift=[]
    for i,(scan,v) in enumerate(zip(scans,d)):
        n=int(np.isfinite(pos[2*(i//2):2*(i//2)+2,:,0]).all(0).sum())
        r=dict(scan=int(scan),support='none',dy='',dx='')
        if np.isfinite(v).all():
            r.update(support='joint' if n>=2 else 'provisional',dy=v[0],dx=v[1])
        drift.append(r)
    table(out/'drift.csv',drift)
    if maps:
        aligned=np.full((len(scans),2,256,256),np.nan,np.float32)
        for i,(scan,v) in enumerate(zip(scans,d)):
            if np.isfinite(v).all():
                for j in (0,1):
                    aligned[i,j]=shift(field[scan-24,6+j],-v,order=1,mode='constant',cval=np.nan)
        np.savez(out/'maps.npz',aligned_nA=aligned,scans=scans,**pred)
    return rows

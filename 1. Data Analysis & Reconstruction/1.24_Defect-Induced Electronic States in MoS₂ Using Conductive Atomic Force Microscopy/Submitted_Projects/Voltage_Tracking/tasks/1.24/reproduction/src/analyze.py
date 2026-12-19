"""Blind sweep-local detection, paired photometry and explicit reasons for gaps."""
from pathlib import Path
import csv,sys,importlib.util
import numpy as np
from scipy.ndimage import map_coordinates,maximum_filter
from scipy.spatial.distance import cdist
import cv2
from native import ROOT, P, OUT, ROSTER, readscan,save
cv2.setNumThreads(1)
prior=ROOT.parent/'solutions/discovery/candidate.py'
spec=importlib.util.spec_from_file_location('legacy',prior);legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
def norm(a):return np.linalg.norm(a,axis=-1)
def broad(m):
    """Broad extrema on the zoomed field. Multiple spatial scales compete at each candidate."""
    u=m-np.median(m,axis=0);u-=np.median(u,axis=1)[:,None]
    found=[]
    for sigma in [6,12,22]:
        z=cv2.GaussianBlur(u,(0,0),sigma)-cv2.GaussianBlur(u,(0,0),sigma*2.7)
        z-=np.median(z); a=abs(z);noise=max(1e-10,1.4826*np.median(a))
        pts=np.argwhere((a==maximum_filter(a,2*sigma+1))&(a>3.5*noise))
        for y,x in pts:
            if min(y,x,255-y,255-x)<24:continue
            val=z[y,x];angle=np.arange(12)*np.pi/6
            rim=map_coordinates(z,[y+2.6*sigma*np.sin(angle),x+2.6*sigma*np.cos(angle)],order=1)
            if np.mean(rim/val>.6)>.34:continue
            found.append([y,x,val/noise])
    peaks=[]
    for p in sorted(found,key=lambda p:-abs(p[2])):
        if all(norm(np.array(p[:2])-q[:2])>18 for q in peaks):peaks.append(p)
    return np.array(peaks).reshape(-1,3)
def broad_track(trace):
    # A track is a chain of repeat-supported detections. No bias or preselected site enters the fit.
    obs=[]
    for t,(a,b) in enumerate(zip(trace[::2],trace[1::2])):
        a,b=broad(a),broad(b);i,j=legacy._mutual(a[:,:2],b[:,:2],16)
        for u,v in zip(a[i],b[j]):
            if u[2]*v[2]>0:obs.append((t,np.array([u[:2],v[:2]]),min(abs(u[2]),abs(v[2]))))
    if not obs:return np.empty((len(trace),0,2))
    t=np.array([o[0] for o in obs]);xy=np.array([o[1] for o in obs]);cent=xy.mean(1)
    strength=np.array([o[2] for o in obs]); available=np.ones(len(t),bool);tracks=[]
    for _ in range(5):
        val=np.full(len(t),-np.inf); parent=np.full(len(t),-1)
        for i in np.flatnonzero(available):
            gap=t[i]-t[:i];d=norm(cent[i]-cent[:i])
            prev=np.flatnonzero(available[:i]&(gap>0)&(gap<=14)&(d<=np.minimum(45,12+3*gap)))
            reward=1+np.minimum(strength[i],15)/12
            val[i]=reward
            if len(prev):
                costs=val[prev]-.045*d[prev]-.22*(gap[prev]-1)
                j=np.argmax(costs)
                if costs[j]>0:val[i]+=costs[j];parent[i]=prev[j]
        if not available.any():break
        i=val.argmax();chain=[]
        while i>=0:chain.append(i);i=parent[i]
        if len(chain)<5:break
        track=np.full((len(trace),2),np.nan)
        for i in chain:
            track[2*t[i]:2*t[i]+2]=xy[i]
            available[(t==t[i])&(norm(cent-cent[i])<30)]=False
        tracks.append((val[chain[0]],track))
    if not tracks:return np.empty((len(trace),0,2))
    return np.stack([tr for _,tr in tracks],axis=1)
def phot(m,p,rad=5,inner=12,outer=20):
    if not np.isfinite(p).all() or min(*p,*(255-p))<outer:return np.full(4,np.nan)
    grid=np.mgrid[-outer:outer+1,-outer:outer+1];r=norm(grid.transpose(1,2,0));patch=map_coordinates(m,grid+p[:,None,None],order=1)
    disk=patch[r<=rad];bg=patch[(r>=inner)&(r<=outer)]
    return np.array([disk.mean(),bg.mean(),disk.mean()-bg.mean(),max((abs(disk)>=19.99).mean(),(abs(bg)>=19.99).mean())])
def rows_for(s,reg,inventory):
    start=ROSTER[s-1]; zoom=s>=3
    radii=(14,32,49) if zoom else (5,12,20)
    images=[];returns=[]
    for n in range(start,start+82):
        w,lab=readscan(n);images.append(w['wData'][:,:,lab.index('CurrentTrace')]*1e9);returns.append(w['wData'][:,:,lab.index('CurrentRetrace')]*1e9)
    images=np.array(images);returns=np.array(returns)
    tracks=broad_track(images) if zoom else legacy.discover(images)[0]
    seen=np.isfinite(tracks[:,:,0]); order=sorted(range(tracks.shape[1]),key=lambda k:(-seen[:,k].sum(),np.nanmedian(tracks[:,k,0])))
    # Broad tracking already ranks by path support and strength.
    if not zoom:tracks=tracks[:,order]
    print('set',s,'tracks',tracks.shape[1],[(int(np.isfinite(tr[:,0]).sum()),np.nanmedian(tr,axis=0).round(1).tolist()) for tr in tracks.transpose(1,0,2)],flush=True)
    records=[];others=[];kexpected=1 if zoom else 2
    for k in range(max(kexpected,tracks.shape[1])):
        tr=tracks[:,k] if k<tracks.shape[1] else np.full((82,2),np.nan)
        for t in range(41):
            n=start+2*t;idx=2*t;xy=tr[idx:idx+2].copy()
            rr=reg[n+1,'pair'];dr=np.array([float(rr['dy']),float(rr['dx'])]) if rr['supported']=='True' else np.zeros(2)
            # If independently validated, pool registered repeat centers; otherwise keep both native centers.
            center=xy.copy()
            if rr['supported']=='True' and np.isfinite(xy).all():
                center[0]=(xy[0]+xy[1]-dr)/2;center[1]=center[0]+dr
            photos=np.array([phot(images[idx+j],center[j],*radii) for j in range(2)])
            ret=np.array([phot(returns[idx+j],center[j],*radii) for j in range(2)])
            reason=[]
            if not np.isfinite(xy).all():reason=['no_repeat_supported_detection']
            elif not np.isfinite(photos).all():reason=['aperture_crosses_edge']
            else:
                if max(photos[:,3])>.01:reason.append('saturation')
                if np.prod(photos[:,2])<=0 or np.any(photos[:,2]*ret[:,2]<=0):reason.append('polarity_not_reproduced')
                if abs(np.diff(photos[:,2])[0])>=min(abs(photos[:,2])):reason.append('repeat_disagreement')
                if rr['supported']=='True' and norm(xy[1]-xy[0]-dr)>(10 if zoom else 5):reason.append('repeat_geometry')
                # Require stronger local contrast than typical displaced disks. Use the same raw traces for all controls.
                for j in range(2):
                    off=(58 if zoom else 30)*np.stack([np.sin(np.arange(12)*np.pi/6),np.cos(np.arange(12)*np.pi/6)],axis=1)
                    ctl=[abs(phot(images[idx+j],center[j]+delta,*radii)[2]) for delta in off]
                    finite=np.array(ctl)[np.isfinite(ctl)]
                    if len(finite)<4 or abs(photos[j,2])<=np.quantile(finite,.9):
                        reason.append('offsite_contrast');break
                if zoom and k==0:
                    for alt in range(1,tracks.shape[1]):
                        qa=tracks[idx:idx+2,alt]
                        if np.isfinite(qa).all():
                            alternate=[abs(phot(images[idx+j],qa[j],*radii)[2]) for j in range(2)]
                            if np.isfinite(alternate).all() and min(alternate)>=.8*min(abs(photos[:,2])):
                                reason.append('competing_site');break
            for j in range(2):
                info=inventory[n+j];r=reg[n+j,'field'];valid=not reason
                vals=dict(set=s,field=1+zoom,sweep=info['sweep'],local_site=k+1,scan=n+j,first_scan=n,repeat=j+1,V=float(info['native_V']),observed_y=xy[j,0],observed_x=xy[j,1],y=center[j,0],x=center[j,1],
                    registered_y=center[j,0]-float(r['dy']) if r['supported']=='True' else np.nan,registered_x=center[j,1]-float(r['dx']) if r['supported']=='True' else np.nan,
                    field_topo_supported=r['supported'],pair_topo_supported=rr['supported'],pair_residual_px=norm(xy[1]-xy[0]-dr) if rr['supported']=='True' else np.nan,
                    disk_radius_px=radii[0],annulus_inner_px=radii[1],annulus_outer_px=radii[2],audit_disk_nA=photos[j,0],audit_bg_nA=photos[j,1],retrace_contrast_nA=ret[j,2],saturation_fraction=photos[j,3],accepted=int(valid),
                    reason='|'.join(reason) or 'repeat_supported_local_site',disk_nA=photos[j,0] if valid else np.nan,bg_nA=photos[j,1] if valid else np.nan,contrast_nA=photos[j,2] if valid else np.nan)
                (records if k<kexpected else others).append(vals)
    return records,others
def run():
    reg={(int(r['scan']),r['frame']):r for r in csv.DictReader((OUT/'transforms.csv').open())}
    inv={int(r['scan']):r for r in csv.DictReader((P/'native-inventory.csv').open())}
    for s in map(int,sys.argv[1:] or [1,2,3,4]):
        data,other=rows_for(s,reg,inv);save(OUT/f'set{s}-tracks.csv',data)
        if other:save(OUT/f'set{s}-alternatives.csv',other)
if __name__=='__main__':run()

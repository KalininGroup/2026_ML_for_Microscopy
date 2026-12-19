"""Exploratory broad-feature template fit with additive row/column nuisance terms."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from native import *
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist
def residual(a):
    return a-a.mean(-2,keepdims=True)-a.mean(-1,keepdims=True)+a.mean((-1,-2),keepdims=True)
pix=np.arange(4,256,8)-.5
yc,xc=np.meshgrid(pix,pix,indexing='ij')
params=np.array([(y,x,s) for s in (20,32,44,56,68) for y in np.arange(4,256,6) for x in np.arange(4,256,6)])
def library():
    mats=[]
    for y,x,s in params:
        g=np.exp(-((yc-y)**2+(xc-x)**2)/(2*s*s))
        mats.append(residual(g).ravel())
    a=np.array(mats,np.float32);return a/np.linalg.norm(a,axis=1)[:,None]
def fit(mats,images):
    # Independent trace/retrace and duplicate fits. Score measures variance explained after nuisance projection.
    small=images.reshape(-1,32,8,32,8).mean((2,4))
    a=residual(small).reshape(-1,1024);a/=np.maximum(np.linalg.norm(a,axis=1)[:,None],1e-10)
    score=a@mats.T
    result=[]
    for row in score:
        j=abs(row).argmax();y,x,s=params[j]
        far=np.hypot(params[:,0]-y,params[:,1]-x)>max(40,s)
        alt=np.max(abs(row[far]))
        result.append(dict(y=int(y),x=int(x),sigma=int(s),cc=float(row[j]),margin=float(abs(row[j])-alt)))
    return result
def aperture(im,p,s):
    # Keep opposed annulus pixels in pairs about the fitted center to balance partial boundary coverage.
    y,x=p;grid=np.mgrid[-115:116,-115:116];dy,dx=grid;r=np.hypot(dy,dx)
    outer=min(112,int(round(2.5*s)));inner=int(round(1.6*s));rd=max(8,int(round(.45*s)))
    inside=(abs(dy)<=min(y,255-y))&(abs(dx)<=min(x,255-x))
    disk=r<=rd;ring=(r>=inner)&(r<=outer)
    use=ring&inside
    cov=use.sum()/ring.sum()
    if not inside[disk].all() or cov<.30:return np.full(4,np.nan),[rd,inner,outer,cov]
    a=im[(y+dy[disk]).astype(int),(x+dx[disk]).astype(int)]
    b=im[(y+dy[use]).astype(int),(x+dx[use]).astype(int)]
    return [a.mean(),b.mean(),a.mean()-b.mean(),max((abs(a)>=19.99).mean(),(abs(b)>=19.99).mean())],[rd,inner,outer,cov]
def run():
    lib=library();meta={int(r['scan']):r for r in csv.DictReader((P/'native-inventory.csv').open())}
    for st in (3,4):
        imgs=[];rets=[];start=ROSTER[st-1]
        for n in range(start,start+82):
            w,lab=readscan(n);imgs.append(w['wData'][:,:,lab.index('CurrentTrace')]*1e9);rets.append(w['wData'][:,:,lab.index('CurrentRetrace')]*1e9)
        ft,fr=fit(lib,np.array(imgs)),fit(lib,np.array(rets))
        coords=np.array([[p['y'],p['x']] for p in ft]);rows=[]
        for t in range(41):
            inds=[2*t,2*t+1];reasons=[]
            sig=int(np.round(np.median([ft[i]['sigma'] for i in inds])))
            for i in inds:
                q,z=ft[i],fr[i];sep=np.linalg.norm(coords[i]-[z['y'],z['x']])
                if min(abs(q['cc']),abs(z['cc']))<.45 or q['cc']*z['cc']<=0:reasons.append('weak_or_opposite_retrace')
                if min(q['margin'],z['margin'])<.045:reasons.append('competing_location')
                if sep>max(12,.5*sig):reasons.append('retrace_position')
            if np.linalg.norm(coords[inds[0]]-coords[inds[1]])>max(12,.5*sig) or ft[inds[0]]['cc']*ft[inds[1]]['cc']<=0:reasons.append('duplicate_position_or_sign')
            neigh=[j for j in range(82) if 0<abs(j//2-t)<=3 and abs(ft[j]['cc'])>=.45 and np.linalg.norm(coords[j]-coords[2*t])<=35]
            if len(set(j//2 for j in neigh))<2:reasons.append('isolated_setting')
            photos=[];radii=[]
            for i in inds:
                a,r=aperture(imgs[i],coords[i],sig)
                photos.append(a);radii.append(r)
            photos=np.array(photos)
            if not np.isfinite(photos).all():reasons.append('insufficient_symmetric_background_or_disk')
            else:
                if max(photos[:,3])>.01:reasons.append('saturation')
                if any(np.sign(photos[j,2])!=np.sign(ft[i]['cc']) for j,i in enumerate(inds)) or abs(np.diff(photos[:,2])[0])>=min(abs(photos[:,2])):reasons.append('repeat_contrast')
            for j,i in enumerate(inds):
                n=start+i;q,z=ft[i],fr[i];r=radii[j];a=photos[j];ok=not reasons
                rows.append(dict(set=st,field=2,sweep=meta[n]['sweep'],local_site=1,scan=n,first_scan=start+2*t,repeat=j+1,V=float(meta[n]['native_V']),y=q['y'],x=q['x'],sigma_px=q['sigma'],trace_cc=q['cc'],trace_margin=q['margin'],retrace_cc=z['cc'],retrace_y=z['y'],retrace_x=z['x'],retrace_sigma=z['sigma'],retrace_margin=z['margin'],disk_radius_px=r[0],annulus_inner_px=r[1],annulus_outer_px=r[2],annulus_fraction=r[3],audit_disk_nA=a[0],audit_bg_nA=a[1],saturation_fraction=a[3],accepted=int(ok),reason='|'.join(dict.fromkeys(reasons)) or 'repeat_supported_broad_feature',disk_nA=a[0] if ok else np.nan,bg_nA=a[1] if ok else np.nan,contrast_nA=a[2] if ok else np.nan))
        save(OUT/f'set{st}-broad.csv',rows)
        print(st,sum(r['accepted'] for r in rows)//2,[(r['V'],r['y'],r['x'],round(r['trace_cc'],2),r['reason']) for r in rows[::10]],flush=True)
if __name__=='__main__':run()

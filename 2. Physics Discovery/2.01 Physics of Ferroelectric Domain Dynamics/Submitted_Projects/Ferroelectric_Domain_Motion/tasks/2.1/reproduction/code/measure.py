"""Fixed height reference, circular phase segmentation and reciprocal transect tracks."""
from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as nd
from intake import ROOT,C,P
O=ROOT/'outputs'
cv2.setNumThreads(1)

def highpass(img):
    img=img.astype('f')
    return img-cv2.GaussianBlur(img,(0,0),4)

def offsets(ref,img):
    """Match disjoint height patches to frame zero with normalized cross correlation."""
    n=ref.shape[0]
    half=n//16
    search=n//7
    samples=[]
    for i,y in enumerate(np.linspace(search+half,n-1-search-half,4).astype(int)):
        for j,x in enumerate(np.linspace(search+half,n-1-search-half,4).astype(int)):
            template=ref[y-half:y+half+1,x-half:x+half+1]
            roi=img[y-half-search:y+half+search+1,x-half-search:x+half+search+1]
            corr=cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
            yy,xx=np.unravel_index(corr.argmax(),corr.shape)
            def refine(a,k):
                if k==0 or k==len(a)-1:return 0.
                return float(np.clip(.5*(a[k-1]-a[k+1])/(a[k-1]-2*a[k]+a[k+1]+1e-12),-.5,.5))
            samples.append([i,j,y,x,yy-search+refine(corr[:,xx],yy),xx-search+refine(corr[yy,:],xx),corr[yy,xx]])
    return np.array(samples)

def translated(img,shift):
    return nd.shift(img,-np.asarray(shift),order=1,mode='constant',cval=np.nan,prefilter=False)

def crossing_set(q,amp,edge,px,level):
    # For each horizontal and vertical transect, keep non-grazing, opposite-state crossings.
    dy,dx=np.gradient(q)
    norm=np.hypot(dx,dy)+1e-7
    out={}
    for axis in (0,1): # 0 = y displacement along a column, 1 = x along a row
        img=q.T if axis==0 else q
        gr=(dy if axis==0 else dx)/norm
        for line in range(12,len(img)-12,12):
            values=img[line]
            idx=np.flatnonzero(((values[:-1]>level)!=(values[1:]>level)) & np.isfinite(values[:-1]+values[1:]))
            if not len(idx):continue
            u=idx+(level-values[idx])/(values[idx+1]-values[idx])
            for k,(pos,z) in enumerate(zip(u,idx)):
                y,x=(z,line) if axis==0 else (line,z)
                if min(x,y,len(img)-1-x,len(img)-1-y)<5 or not np.isfinite(norm[y,x]) or abs(gr[y,x])<.7071:continue
                slope=np.sign(values[z+1]-values[z])
                # All crossings count for spacing, including grazing crossings.
                gap=min(pos-u[k-1] if k else np.inf,u[k+1]-pos if k+1<len(u) else np.inf)
                out.setdefault((axis,line,int(slope)),[]).append(dict(u=pos,nx=-dx[y,x]/norm[y,x],ny=-dy[y,x]/norm[y,x],gap_nm=min(1000,gap*px),amp_pm=amp[y,x]*1e12,relief=edge[y,x]))
    return out

def measure(tag,mode='fixed'):
    meta=pd.read_csv(P/'native-frames.csv').query('series==@tag').reset_index(drop=True)
    heights,phases,amps=[np.load(C/f'{tag}_{r}.npy',mmap_mode='r') for r in ('height','phase','amplitude')]
    px=meta.x_step_nm[0]
    roi_ref=highpass(heights[0]*1e9)
    ed=nd.gaussian_gradient_magnitude(roi_ref,2)
    ref=np.deg2rad(phases[0])
    theta=np.angle(np.mean(np.exp(2j*ref)))/2
    if np.cos(theta-np.pi)<0: theta+=np.pi
    all_tracks=[]; registration=[]; coverage=[]; patches=[]
    prev={}; prev_ids={}; next_id=0
    qsave=[]; samples=[]
    for i,r in enumerate(meta.itertuples()):
        tiles=offsets(roi_ref,highpass(heights[i]*1e9))
        usable=tiles[:,6]>.35
        fit=(tiles[:,0]+tiles[:,1])%2==0
        if not (fit&usable).any(): raise ValueError(f'no reference patches {tag}{i}')
        shift=np.median(tiles[fit&usable,4:6],axis=0)
        if mode=='raw': shift=np.zeros(2)
        if mode=='alternate':shift=np.median(tiles[~fit&usable,4:6],axis=0)
        residual=tiles[:,4:6]-shift
        check=~fit&usable
        valid_delta=check&lastcheck if i else check
        diff=residual-lastres if i else residual*0
        pair_bound=np.quantile(np.linalg.norm(diff[valid_delta],axis=1),.9)*px if valid_delta.any() else np.nan
        for j,t in enumerate(tiles):
            patches.append((tag,i,*t,fit[j],usable[j],*residual[j]))
        q=nd.gaussian_filter(np.cos(np.deg2rad(phases[i])-theta),1.25)
        q=translated(q,shift)
        amp=translated(amps[i],shift)
        if mode=='fixed': qsave.append(q.astype('f'))
        level=.12 if mode=='threshold' else 0.
        cur=crossing_set(q,amp,ed,px,level)
        ids={}
        matched=0
        for key,points in cur.items():
            older=prev.get(key,[])
            old_u=np.array([p['u'] for p in older])
            new_u=np.array([p['u'] for p in points])
            for j,p in enumerate(points):
                k=np.argmin(abs(old_u-p['u'])) if len(old_u) else None
                if k is None or abs(old_u[k]-p['u'])*px>300 or np.argmin(abs(new_u-old_u[k]))!=j:
                    ids[key,j]=next_id; next_id+=1; continue
                a=older[k]; tid=prev_ids[key,k]; ids[key,j]=tid
                axis,line,sgn=key
                x,y=(line,a['u']) if axis==0 else (a['u'],line)
                normal=a['ny'] if axis==0 else a['nx']
                d=(p['u']-a['u'])*px*normal
                closest=np.flatnonzero(valid_delta)
                if len(closest):
                    tile=closest[np.argmin((tiles[closest,2]-y)**2+(tiles[closest,3]-x)**2)]
                    drift=px*(diff[tile,0]*a['ny']+diff[tile,1]*a['nx'])
                else: drift=np.nan
                all_tracks.append((tag,i,tid,axis,line,sgn,x,y,p['u'],a['nx'],a['ny'],d,a['gap_nm'],a['amp_pm'],a['relief'],drift,pair_bound,r.volts,r.elapsed_s))
                matched+=1
        if mode=='fixed':
            for (axis,line,sgn),points in cur.items():
                for j,p in enumerate(points):
                    x,y=(line,p['u']) if axis==0 else (p['u'],line)
                    samples.append((tag,i,ids[(axis,line,sgn),j],axis,line,x,y,p['nx'],p['ny'],p['gap_nm'],p['amp_pm'],p['relief']))
        coverage.append((tag,i,sum(map(len,prev.values())),sum(map(len,cur.values())),matched))
        registration.append((tag,i,shift[1],shift[0],int(sum(fit&usable)),int(sum(check)),np.quantile(np.linalg.norm(residual[check],axis=1),.9)*px,pair_bound,np.rad2deg(theta)))
        prev,prev_ids,lastres,lastcheck=cur,ids,residual,check
    pd.DataFrame(all_tracks,columns='series frame track axis line slope x0_px y0_px end_axis_px nx ny d_nm gap_nm amp_pm relief ref_d_nm ref_bound_nm volts elapsed_s'.split()).to_csv(O/f'{tag}-{mode}-tracks.csv.gz',index=False,float_format='%.7g')
    pd.DataFrame(registration,columns='series frame dx_px dy_px nfit ncheck fixed_res_p90_nm pair_res_p90_nm phase_axis_deg'.split()).to_csv(O/f'{tag}-{mode}-registration.csv',index=False)
    pd.DataFrame(coverage,columns='series frame previous current matched'.split()).to_csv(O/f'{tag}-{mode}-coverage.csv',index=False)
    if mode=='fixed':
        pd.DataFrame(samples,columns='series source track axis line x y nx ny gap_nm amp_pm relief'.split()).to_csv(O/f'{tag}-sources.csv.gz',index=False,float_format='%.8g')
        pd.DataFrame(patches,columns='series frame row col y x dy dx ncc fit usable ry rx'.split()).to_csv(O/f'{tag}-height-patches.csv.gz',index=False)
        np.save(C/f'{tag}-aligned.npy',np.stack(qsave))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('series',nargs='+')
    ap.add_argument('--mode',choices=['fixed','raw','alternate','threshold'],default='fixed')
    args=ap.parse_args()
    for tag in args.series:measure(tag,args.mode)

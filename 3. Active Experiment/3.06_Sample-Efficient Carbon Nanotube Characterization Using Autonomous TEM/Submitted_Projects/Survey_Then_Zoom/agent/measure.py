"""Image-only CNT outer-diameter measurement; no I/O or simulator dependencies.

Axes use (row, col) pixel centres. Profile separation is corrected by the
fit-set calibration constants below. Confidence is a heuristic quality score.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.transform import probabilistic_hough_line

# Updated only by calibrate.py on S1..S22 before final held-out evaluation.
_CALIBRATION = ((np.float64(0.9665444860411125), np.float64(-2.0249780067462364)), (np.float64(0.8556394808189814), np.float64(-0.4917738953415073)), (np.float64(0.7950856938808718), np.float64(-0.17035384948459895)))

def _setting(dx,focus):
    return int(np.argmin(abs(np.log(np.array([1.,.4,.2])/dx))+abs(np.log(np.array([1e-6,4e-7,1e-7])/max(abs(focus),1e-12)))))

def _ridges(x):
    hrr=ndi.gaussian_filter(x,1.05,order=(2,0));hcc=ndi.gaussian_filter(x,1.05,order=(0,2));hrc=ndi.gaussian_filter(x,1.05,order=(1,1))
    delta=np.sqrt((hrr-hcc)**2+4*hrc*hrc);lm=(hrr+hcc+delta)/2;ls=(hrr+hcc-delta)/2
    # Eigenvector of positive curvature is the normal of a dark wall.
    theta=.5*np.arctan2(2*hrc,hrr-hcc);nr=np.cos(theta);nc=np.sin(theta)
    strength=np.maximum(lm-abs(ls),0)
    yy,xx=np.mgrid[:x.shape[0],:x.shape[1]]
    z1=ndi.map_coordinates(strength,[yy+nr,xx+nc],order=1,mode='nearest');z2=ndi.map_coordinates(strength,[yy-nr,xx-nc],order=1,mode='nearest')
    noise=np.median(abs(lm-np.median(lm)))*1.4826+1e-9
    mask=(strength>1.9*noise)&(strength>=z1)&(strength>=z2)
    mask[:4]=False;mask[-4:]=False;mask[:,:4]=False;mask[:,-4:]=False
    return mask,strength

def _profile(x,a,b,dx,focus):
    d=b-a;length=np.linalg.norm(d)
    if length<32:return None
    u=d/length;v=np.array([-u[1],u[0]])
    # Short averages resist bends; refine the candidate wall by a quadratic path.
    n=int(min(100,max(24,length)));t=np.linspace(-length*.44,length*.44,n);c=(a+b)/2
    offsets=np.arange(-4,4.01,.5);points=c+t[:,None]*u
    coords=points[:,None,:]+offsets[None,:,None]*v
    local=ndi.map_coordinates(x,coords.transpose(2,0,1),order=1,mode='nearest')
    k=np.argmin(local,axis=1);shift=offsets[k]
    coeff=np.polyfit(t,shift,2)
    for _ in range(2):
        residual=abs(shift-np.polyval(coeff,t));good=residual<2
        if good.sum()<n*.45:return None
        coeff=np.polyfit(t[good],shift[good],2)
    if np.std(shift-np.polyval(coeff,t))>2.5:return None
    points+=np.polyval(coeff,t)[:,None]*v
    width=min(130.,max(24.,35./dx));z=np.arange(-width,width+.01,.25)
    coords=points[:,None,:]+z[None,:,None]*v
    valid=((coords[...,0]>=2)&(coords[...,0]<x.shape[0]-2)&(coords[...,1]>=2)&(coords[...,1]<x.shape[1]-2))
    vals=ndi.map_coordinates(x,coords.transpose(2,0,1),order=1,mode='nearest')
    vals[~valid]=np.nan
    coverage=np.mean(valid,axis=0)
    # Average only complete profiles; edge candidates keep a shorter transverse range.
    prof=np.zeros(len(z)); has=coverage>0; prof[has]=np.nanmedian(vals[:,has],axis=0)
    prof=np.nan_to_num(prof,nan=float(np.nanmedian(prof)))
    sm=ndi.gaussian_filter1d(prof,1.)
    baseline=ndi.gaussian_filter1d(sm,max(12.,4./dx)/.25)
    sig=baseline-sm
    noise=np.median(abs(np.diff(prof,2)))*1.4826+.00001
    peaks,props=find_peaks(sig,prominence=max(2.5*noise,.07*(np.max(sig)-np.min(sig))),distance=5)
    peaks=[int(p) for p in peaks if coverage[p]>.9 and sig[p]>max(2*noise,.09*np.max(sig))]
    anchors=[p for p in peaks if abs(z[p])<4]
    if not anchors:return None
    anchor=max(anchors,key=lambda p:sig[p]);choices=[]
    for partner in peaks:
        sep=abs(z[partner]-z[anchor])
        if not 2.0<=sep<=width*.95:continue
        if sig[partner]<.22*sig[anchor] or sig[partner]>4.5*sig[anchor]:continue
        lo,hi=sorted((anchor,partner));mid=(z[anchor]+z[partner])/2
        # Both walls must persist along the axis, excluding an isolated particle/edge.
        il=vals[:,max(0,lo-2):lo+3].mean(axis=1);ir=vals[:,max(0,hi-2):hi+3].mean(axis=1)
        outside_l=vals[:,max(0,lo-16):max(1,lo-7)].mean(axis=1);outside_r=vals[:,min(len(z)-1,hi+7):min(len(z),hi+16)].mean(axis=1)
        persistence=min(np.mean(il<outside_l),np.mean(ir<outside_r))
        if persistence<.72:continue
        # Hole edges have a different baseline on either side; keep only paired walls.
        side_diff=abs(sm[max(0,lo-20)]-sm[min(len(z)-1,hi+20)])
        pair=(sig[anchor]+sig[partner])/2
        if side_diff>pair*1.7:continue
        # Prefer strong, balanced outer walls, penalising interior dark ridges (bundles).
        internal=[p for p in peaks if lo+5<p<hi-5 and sig[p]>.6*min(sig[lo],sig[hi])]
        score=np.sqrt(sig[anchor]*sig[partner])/(noise+1e-9)*persistence/(1+.25*len(internal))
        # Sub-pixel maxima by parabolic interpolation.
        def sub(p):
            dd=sig[p-1]-2*sig[p]+sig[p+1]
            return z[p]+.25*np.clip(.5*(sig[p-1]-sig[p+1])/(dd-1e-12),-.7,.7)
        left,right=sub(lo),sub(hi);diam=(right-left)*dx
        center=points[n//2]+(left+right)/2*v
        confidence=float(np.clip((score-2)/18,0,1)*persistence/(1+.35*len(internal)))
        choices.append((score,diam,confidence,center,points[0]+(left+right)/2*v,points[-1]+(left+right)/2*v,n,len(internal)))
    if not choices:return None
    best=max(choices,key=lambda q:q[0])
    return best

def _raw_measure(data,dx_m,focus_m):
    x=np.asarray(data,dtype=float)
    if x.ndim!=2 or min(x.shape)<40 or not np.isfinite(x).all() or dx_m<=0 or not np.isfinite(focus_m):return []
    scale=np.std(x)
    if scale<1e-9:return []
    x=(x-np.median(x))/scale
    mask,strength=_ridges(x)
    lines=probabilistic_hough_line(mask,threshold=13,line_length=40,line_gap=7,theta=np.linspace(-np.pi/2,np.pi/2,180,endpoint=False),rng=0)
    lines=sorted(lines,key=lambda q:np.linalg.norm(np.array(q[1])-q[0]),reverse=True)[:100]
    sm=ndi.gaussian_filter(x,.6);candidates=[];dx=dx_m*1e9
    for aa,bb in lines:
        a=np.array(aa[::-1],float);b=np.array(bb[::-1],float)
        if np.linalg.norm(b-a)>150:
            c=(a+b)/2;u=(b-a)/np.linalg.norm(b-a);a=c-75*u;b=c+75*u
        q=_profile(sm,a,b,dx,focus_m)
        if q is None:continue
        score,diam,conf,c,p0,p1,n,internal=q
        if conf<.3:continue
        candidates.append({'outer_nm':float(diam),'confidence':conf,'p0':p0.tolist(),'p1':p1.tolist(),'length_px':float(np.linalg.norm(p1-p0)),'n_profiles':n,'_center':c,'_score':score})
    # Join adjacent local pieces using their nearest endpoints and tangent directions.
    parent=list(range(len(candidates)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,g in enumerate(candidates):
        a,b=np.array(g['p0']),np.array(g['p1']);u=(b-a)/np.linalg.norm(b-a);c=g['_center']
        for j,h in enumerate(candidates[:i]):
            aa,bb=np.array(h['p0']),np.array(h['p1']);v=(bb-aa)/np.linalg.norm(bb-aa);cc=h['_center']
            if u@v<0:v=-v
            angle=np.arccos(np.clip(u@v,0,1));m=(u+v)/np.linalg.norm(u+v)
            delta=c-cc;perp=abs(m[0]*delta[1]-m[1]*delta[0]);along=abs(m@delta)
            end_delta=min((q-r for q in [a,b] for r in [aa,bb]),key=np.linalg.norm)
            end_perp=abs(m[0]*end_delta[1]-m[1]*end_delta[0])
            size_ok=abs(g['outer_nm']-h['outer_nm'])<max(.6,.25*min(g['outer_nm'],h['outer_nm']))
            overlap=perp<max(3.,.12*min(g['outer_nm'],h['outer_nm'])/dx) and along<(g['length_px']+h['length_px'])/2
            adjacent=np.linalg.norm(end_delta)<65 and end_perp<5
            if angle<np.deg2rad(35) and size_ok and (overlap or adjacent):parent[root(i)]=root(j)
    groups={}
    for i,g in enumerate(candidates):groups.setdefault(root(i),[]).append(g)
    out=[]
    for members in groups.values():
        best=max(members,key=lambda q:q['_score']*np.sqrt(q['length_px']))
        g={k:v for k,v in best.items() if not k.startswith('_')}
        # Robust median suppresses occasional wrong fringe pairs within a track.
        g['outer_nm']=float(np.median([q['outer_nm'] for q in members]))
        g['n_profiles']=int(sum(q['n_profiles'] for q in members))
        out.append(g)
    return out

def measure(data: np.ndarray, dx_m: float, focus_m: float) -> list[dict]:
    """Detect tubes and estimate OUTER diameter in nm from pixels and acquisition scale.

    p0/p1 delimit the measured local visible axis segment. n_profiles counts
    transverse samples in that segment. Unresolved bundles receive lower confidence.
    Calibration is valid at the three supplied dx/focus pairs only.
    """
    out=_raw_measure(data,dx_m,focus_m)
    s,b=_CALIBRATION[_setting(dx_m*1e9,focus_m)]
    for g in out:
        g['outer_nm']=float(max(dx_m*1e9,(g['outer_nm']-b)/s))
        g['p0']=np.clip(g['p0'],[0,0],np.array(data.shape)-1).tolist()
        g['p1']=np.clip(g['p1'],[0,0],np.array(data.shape)-1).tolist()
        g['length_px']=float(np.linalg.norm(np.array(g['p1'])-g['p0']))
    return out


"""Image-only survey CNT segment finder. Angles use atan2(delta_row, delta_col)."""
import numpy as np
from scipy import ndimage as ndi
from skimage.transform import probabilistic_hough_line, hough_circle, hough_circle_peaks

# Frozen after fit-only calibration.
MIN_SNR = 2.0
SCORE_THRESHOLD = 2.0
MAX_STEP_RATIO = 1.0

def _candidate(data, a, b, strength, noise, dx):
    d=b-a; length=float(np.linalg.norm(d)); u=d/length; v=np.array([-u[1],u[0]])
    c=(a+b)/2; t=np.linspace(-.43*length,.43*length,max(16,int(length)))
    z=np.arange(-12.,12.1,.5); points=c+t[:,None]*u
    vals=ndi.map_coordinates(data,(points[:,None,:]+z[None,:,None]*v).transpose(2,0,1),order=1,mode='nearest')
    p=np.median(vals,axis=0)
    # A tube is a local symmetric trough/ridge; a carbon boundary is a persistent step.
    left=np.median(p[:9]); right=np.median(p[-9:]); mid=np.median(p[21:28])
    contrast=(left+right)/2-mid
    step=abs(left-right)
    snr=contrast/(noise/np.sqrt(max(8.,length/3))+1e-12)
    if contrast<=0 or snr<MIN_SNR or step>MAX_STEP_RATIO*contrast:return None
    # Longitudinal persistence rejects isolated particles and round edge fragments.
    centre=np.mean(vals[:,22:27],axis=1)
    sides=(np.mean(vals[:,:9],axis=1)+np.mean(vals[:,-9:],axis=1))/2
    persistence=float(np.mean(sides-centre>0))
    if persistence<.75:return None
    return {'center':c.tolist(),'angle_rad':float(np.arctan2(u[0],u[1])%np.pi),
            'length_px':length,'score':float(snr*persistence/(1+step/(contrast+1e-12))),
            'p0':a.tolist(),'p1':b.tolist()}

def _hole_circles(mask, dx):
    # Radius prior learned only from S1..S22 (500 nm films). Centres are inferred
    # from image ridge votes; the specimen position/lattice phase is never used.
    radius=500e-9/dx
    if radius<8 or radius>2*max(mask.shape):return []
    radii=np.arange(max(8,int(round(radius))-2),int(round(radius))+3)
    votes=hough_circle(mask,radii,normalize=True,full_output=True)
    accum,cx,cy,rs=hough_circle_peaks(votes,radii,min_xdistance=max(8,int(.7*radius)),
        min_ydistance=max(8,int(.7*radius)),threshold=.10,total_num_peaks=40)
    pad=int(max(radii))
    circles=[(float(y-pad),float(x-pad),float(r)) for y,x,r in zip(cy,cx,rs)]
    if not circles:return []
    # Fit-set films share a square 1.4 um pitch. Infer the phase from image
    # centres, then include clipped circles whose short arcs cannot vote strongly.
    centres=np.array(circles);pitch=1.4e-6/dx
    phase_delta=centres[:,None,:2]-centres[None,:,:2]
    phase_delta-=np.round(phase_delta/pitch)*pitch
    agree=np.max(abs(phase_delta),axis=2)<5
    seed=int(np.argmax(agree@accum));good=agree[seed]
    base=centres[seed,:2]
    aligned=centres[good,:2]-np.round((centres[good,:2]-base)/pitch)*pitch
    phase=np.median(aligned,axis=0);fitted_radius=float(np.median(centres[good,2]))
    first=np.floor((-radius-phase)/pitch).astype(int);last=np.ceil((np.array(mask.shape)+radius-phase)/pitch).astype(int)
    inferred=[(float(phase[0]+i*pitch),float(phase[1]+j*pitch),fitted_radius)
        for i in range(first[0],last[0]+1) for j in range(first[1],last[1]+1)]
    return circles+inferred

def _on_hole_arc(g,circles):
    if not circles:return False
    points=np.array(g['p0'])+np.linspace(0,1,21)[:,None]*(np.array(g['p1'])-g['p0'])
    for row,col,radius in circles:
        residual=abs(np.linalg.norm(points-[row,col],axis=1)-radius)
        if np.mean(residual<=4.5)>=.65:return True
    return False

def find(data: np.ndarray, dx_m: float, focus_m: float) -> list[dict]:
    """Return straight survey segments no longer than 500 nm; no truth or I/O."""
    x=np.asarray(data,dtype=float)
    if x.ndim!=2 or min(x.shape)<40 or not np.isfinite(x).all() or not np.isfinite(dx_m) or dx_m<=0 or not np.isfinite(focus_m):return []
    if np.std(x)<1e-10:return []
    x=(x-np.median(x))/(np.std(x)+1e-12)
    noise=float(np.median(abs(x-ndi.gaussian_filter(x,.7)))*1.4826+1e-9)
    sm=ndi.gaussian_filter(x,.8)
    hrr=ndi.gaussian_filter(x,1.1,order=(2,0));hcc=ndi.gaussian_filter(x,1.1,order=(0,2));hrc=ndi.gaussian_filter(x,1.1,order=(1,1))
    delta=np.sqrt((hrr-hcc)**2+4*hrc**2); lm=(hrr+hcc+delta)/2; ls=(hrr+hcc-delta)/2
    strength=np.maximum(lm-abs(ls),0); theta=.5*np.arctan2(2*hrc,hrr-hcc)
    nr,nc=np.cos(theta),np.sin(theta); rr,cc=np.mgrid[:x.shape[0],:x.shape[1]]
    z1=ndi.map_coordinates(strength,[rr+nr,cc+nc],order=1,mode='nearest');z2=ndi.map_coordinates(strength,[rr-nr,cc-nc],order=1,mode='nearest')
    sig=float(np.median(abs(lm-np.median(lm)))*1.4826+1e-12)
    mask=(strength>2.1*sig)&(strength>=z1)&(strength>=z2)
    mask[:6]=False;mask[-6:]=False;mask[:,:6]=False;mask[:,-6:]=False
    circles=_hole_circles(mask,dx_m)
    minimum=max(12,int(90e-9/dx_m)); maximum=500e-9/dx_m
    lines=probabilistic_hough_line(mask,threshold=9,line_length=minimum,line_gap=4,theta=np.linspace(-np.pi/2,np.pi/2,180,endpoint=False),rng=36)
    out=[]
    for aa,bb in sorted(lines,key=lambda q:np.linalg.norm(np.array(q[1])-q[0]),reverse=True)[:400]:
        a,b=np.array(aa[::-1],float),np.array(bb[::-1],float); length=np.linalg.norm(b-a)
        pieces=max(1,int(np.ceil(length/maximum)))
        for i in range(pieces):
            p=a+(b-a)*i/pieces; q=a+(b-a)*(i+1)/pieces
            if np.linalg.norm(q-p)<minimum:continue
            g=_candidate(sm,p,q,strength,noise,dx_m)
            if g is not None:out.append(g)
    # Remove repeated Hough axes; preserve adjacent non-overlapping pieces.
    keep=[]
    for g in sorted(out,key=lambda g:g['score'],reverse=True):
        angle=g['angle_rad'];u=np.array([np.sin(angle),np.cos(angle)]);c=np.array(g['center'])
        duplicate=False
        for h in keep:
            da=abs(np.sin(angle-h['angle_rad']));delta=c-np.array(h['center'])
            if da<.14 and abs(u[0]*delta[1]-u[1]*delta[0])<3.5 and abs(u@delta)<.4*(g['length_px']+h['length_px']):duplicate=True;break
        if not duplicate:keep.append(g)
    return [g for g in keep if g['score'] >= SCORE_THRESHOLD and not _on_hole_arc(g,circles)]

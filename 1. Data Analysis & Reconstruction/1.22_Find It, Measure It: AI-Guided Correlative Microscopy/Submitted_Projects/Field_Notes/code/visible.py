"""Survey description and paired scan information available during selection."""

import common
import numpy as np
from itertools import product
from adapter import clean_quadrants
from scipy.ndimage import gaussian_filter
def check(cond,msg):
    if not cond: raise ValueError(msg)

HEADER='ID Cu Zn SE Fine Span Axis Support'

def scaled(a):
    return int(round(1000*float(a)))

def summaries(arr):
    check(set(arr)==set(common.SURVEY_KEYS), 'Unexpected channel')
    check(all(a.shape==(96,96) for a in arr.values()),'Survey geometry mismatch')
    cu,zn,se,ne,nw,southeast,sw,support=(arr[k] for k in common.SURVEY_KEYS)
    check(support.dtype==np.bool_, 'Invalid mask')
    check(all(np.isfinite(arr[k]).all() for k in common.SURVEY_KEYS[:-1]),'Expected finite survey')
    total=ne+nw+southeast+sw
    check((total>1e-9).all(),'Invalid quadrant sum')
    right=(ne+southeast-nw-sw)/total
    down=(southeast+sw-ne-nw)/total
    height=clean_quadrants(dict(ne=ne,nw=nw,se=southeast,sw=sw))
    rows=[]
    for i in range(36):
        y,x=divmod(i,6)
        region=np.s_[16*y:16*y+16,16*x:16*x+16]
        good=support[region]&np.isfinite(height[region])
        if good.mean()<.8: continue
        medians=[scaled(np.median(ch[region][good])) for ch in (cu,zn,se)]
        def difference(ch):
            def smooth(scale):
                s=gaussian_filter(good.astype(float),scale,mode='reflect')
                return np.divide(gaussian_filter(ch[region]*good,scale,mode='reflect'),s,
                                 out=np.zeros((16,16)),where=s>.10)
            return (smooth(.5)-smooth(16/12))[good]
        dx,dy=difference(right),difference(down)
        strength=np.percentile(np.hypot(dx,dy),75)
        spread=np.subtract(*np.percentile(height[region][good],[75,25]))
        # Circular orientation strength. A single direction modulo 180 degrees gives 100.
        axis=np.abs(np.sum((dx+1j*dy)**2))/max(1.e-14,np.sum(dx*dx+dy*dy))
        rows.append([i+1,*medians,scaled(strength),scaled(spread),round(100*float(axis)),round(100*float(good.mean()))])
    return rows

def card(ident,rows):
    return ident+' '+HEADER+'\n'+'\n'.join(' '.join(map(str,r)) for r in rows)+'\n'

def plane(a,mask):
    y,x=np.indices(a.shape,dtype=float)
    m=mask&np.isfinite(a)
    design=np.column_stack((x[m],y[m],np.ones(m.sum())))
    check(len(design)>=4 and np.linalg.matrix_rank(design)==3,'Cannot fit plane')
    b=np.linalg.lstsq(design,a[m],rcond=None)[0]
    rem=np.where(m,a-(b[0]*x+b[1]*y+b[2]),np.nan)
    return rem,float(np.sqrt(np.mean(rem[m]**2)))

def region(idx):
    check(type(idx)==int and 1<=idx<=36,'Unknown position')
    y,x=divmod(idx-1,6)
    return np.s_[16*y:16*y+16,16*x:16*x+16]

def post_coverage(two):
    """Only the two commanded patches in acquisition coordinates. No ground truth offset."""
    check(isinstance(two,np.ndarray) and two.shape==(2,16,16) and not np.isinf(two).any(),'Expected two patches')
    a,b=two
    va,vb=np.isfinite(a),np.isfinite(b)
    counts=[int(v.sum()) for v in (va,vb,va&vb)]
    upper=min(counts[:2])
    def score(ix,iy):
        left=np.s_[max(0,iy):min(16,16+iy),max(0,ix):min(16,16+ix)]
        right=np.s_[max(0,-iy):min(16,16-iy),max(0,-ix):min(16,16-ix)]
        common=va[left]&vb[right]
        n=int(common.sum())
        if n<48:return None
        aa,bb=a[left],b[right]
        try:
            ar,sa=plane(aa,common)
            br,sb=plane(bb,common)
        except ValueError:
            return None
        if min(sa,sb)<1.e-10:return None
        co=float(np.mean(ar[common]*br[common])/(sa*sb))
        return dict(dx=ix,dy=iy,n=n,r=round(max(-1,min(co,1)),5),trace_nm=round(sa*1000,3),return_nm=round(sb*1000,3))
    options=[r for x in range(-3,4) for y in range(-3,4) if (r:=score(x,y)) is not None]
    best=sorted(options,key=lambda v:(-v['r'],-v['n'],abs(v['dx'])+abs(v['dy'])))[:2]
    return dict(trace=counts[0],retrace=counts[1],same_index=counts[2],upper_pixels=upper,area=256,
                insufficient_even_if_aligned=bool(5*upper<4*256),correlation_candidates=best,
                closure='Two observed footprints only. Absolute location unverified.')

def translated(mask,x,y):
    m=np.zeros((16,16),bool)
    mx,my=16-abs(x),16-abs(y)
    i,j,k,l=max(y,0),max(x,0),max(-y,0),max(-x,0)
    m[i:i+my,j:j+mx]=mask[k:k+my,l:l+mx]
    return m

def bounds(two):
    check(isinstance(two,np.ndarray) and two.shape==(2,16,16) and two.dtype.kind=='f' and not np.isinf(two).any(),'Expect two simulated 16 by 16 patches')
    # For a 100 nm square pixel, exactly nine integer translations lie within 150 nm.
    moves=list(product(range(-1,2),repeat=2))
    A,B=[np.stack([translated(np.isfinite(a),*d) for d in moves]) for a in two]
    overlap=(A[:,None,:,:]&B[None,:,:,:]).sum(axis=(2,3))
    lo,hi=int(overlap.min()),int(overlap.max())
    return dict(lo=lo,hi=hi,combinations=int(overlap.size),
                finding='insufficient' if hi<205 else 'area robust if located' if lo>=205 else 'position sensitive')

def readback(two):
    return {**post_coverage(two),**bounds(two)}

def compact(two):
    p=readback(two)
    out=f"pixels {p['trace']}/{p['retrace']}, same indices {p['same_index']}. If located, {p['lo']}-{p['hi']}/256 shared. {p['finding']}."
    for c in p['correlation_candidates']:
        out+=f" Relative ({c['dx']},{c['dy']}) r={c['r']:.3f}, n={c['n']}, RMS {c['trace_nm']:.1f}/{c['return_nm']:.1f} nm."
    return out


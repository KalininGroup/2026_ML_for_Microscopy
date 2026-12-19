"""Common signed Fourier origin, split-half and clipping diagnostics."""
import hashlib
import numpy as np
from scipy.fft import fft2,ifft2,dctn,idctn
from scipy.ndimage import fourier_shift

def rectangles(shape):
    h,w=shape
    rows=slice(h//3,2*h//3)
    return {'left':(rows,slice(w//8,3*w//8)), 'right':(rows,slice(5*w//8,7*w//8))}


def rectangle(z):
    roi=rectangles(z.shape)
    return float(z[roi['right']].mean()-z[roi['left']].mean())


def phase(z):
    """Least-squares lift of wrapped first differences with free boundaries."""
    h,w=z.shape
    dy=np.angle(z[1:]*z[:-1].conj());dx=np.angle(z[:,1:]*z[:,:-1].conj())
    residues=int(np.count_nonzero(np.abs(np.diff(dy,axis=1)-np.diff(dx,axis=0))>np.pi))
    rhs=np.zeros((h,w));rhs[1:]-=dy;rhs[:-1]+=dy;rhs[:,1:]-=dx;rhs[:,:-1]+=dx
    ev=2*np.cos(np.pi*np.arange(h)[:,None]/h)+2*np.cos(np.pi*np.arange(w)/w)-4
    ev[0,0]=1.
    out=dctn(rhs,type=2,norm='ortho')/ev;out[0,0]=0.
    return idctn(out,type=2,norm='ortho'),residues


def check_grid(src,shape,k,r,search):
    if min(shape)<32 or min(src)<32 or any(s>d for s,d in zip(shape,src)):raise ValueError('Invalid grid')
    if not (2<=r<min(shape)/2 and 0<=search<r):raise ValueError('Need 0 ≤ search < radius < half the output grid')
    if any(abs(ki)+r>=n/2 for ki,n in zip(k,src)) or np.hypot(*k)<=2*r:raise ValueError('Carrier near DC, conjugate or Nyquist')


def sample(a,k,shape,r,search,shifts):
    """Use one signed origin. Only peaks in the nonzero passband can win."""
    h,w=shape
    fy=np.arange(h)-h//2;fx=np.arange(w)-w//2
    radius=np.hypot(fy[:,None],fx[None,:])
    window=.5+.5*np.cos(np.pi*np.clip(2*radius/r-1,0,1))
    rows=fy+k[0];cols=fx+k[1]
    bands=np.zeros((3,h,w),complex)
    firsts={};peaks=[];strength=[];digests=set()
    ambiguous=[];outside=[];excluded=[];edge=[];suspect=[];ratios=[]
    u=np.s_[h//2-search:h//2+search+1,w//2-search:w//2+search+1]
    inside=window[u]>0
    # Include the complete circular passband when checking the user's search extent.
    omitted=(window>0).copy()
    omitted[u]=False
    upper=np.iinfo(a.dtype).max if a.dtype.kind in 'iu' else None
    max_high=max_low=max_rail=0.
    negative=False
    n=len(a);length=n//2
    if not n:raise ValueError('Empty stack')
    for i,picture in enumerate(a):
        if not np.isfinite(picture).all() or picture.mean()<=0:raise ValueError('Nonfinite or nonpositive mean')
        high=picture.max()
        high_fraction=float(np.mean(picture==high))
        low_fraction=float(np.mean(picture==0))
        max_high=max(max_high,high_fraction)
        max_low=max(max_low,low_fraction)
        if upper is not None and high==upper:max_rail=max(max_rail,high_fraction)
        if (upper is not None and high==upper) or high_fraction>=.05 or low_fraction>=.05:
            suspect.append(i)
        negative=negative or bool(picture.min()<0)
        image=np.ascontiguousarray(picture,dtype=float)
        digests.add(hashlib.sha256(image).digest())
        F=fft2(image,norm='forward',workers=1)
        patch=F[np.ix_(rows%a.shape[1],cols%a.shape[2])]
        del F,image
        amp=abs(patch[u])
        v=np.where(inside,amp,-np.inf)
        dy,dx=np.unravel_index(np.argmax(v),v.shape)
        best=v[dy,dx]
        v[dy,dx]=-np.inf
        runner=float(v.max()/best) if best>0 and v.size>1 else None
        ratios.append(runner)
        if best<=0 or (runner is not None and runner>=.95):ambiguous.append(i)
        if np.any(amp[~inside]>=.95*best):excluded.append(i)
        if np.any(np.abs(patch[omitted])>=.95*best):outside.append(i)
        if search and max(abs(dy-search),abs(dx-search))==search:edge.append(i)
        peaks.append((int(k[0]+dy-search),int(k[1]+dx-search)))
        z=ifft2(np.fft.ifftshift(patch*window),norm='forward',workers=1)
        if shifts is not None:z=ifft2(fourier_shift(fft2(z,workers=1),shifts[i]),workers=1)
        strength.append(float(2*np.mean(abs(z))/picture.mean()))
        for j in ([0,1] if i<length else [0,2] if i>=n-length else [0]):
            if j not in firsts:firsts[j]=z.copy()
            factor=np.sum(z*firsts[j].conj())
            bands[j]+=z*np.exp(-1j*np.angle(factor))
    bands[0]/=n
    if length:bands[1:]/=length
    unique,cnt=np.unique(peaks,axis=0,return_counts=True)
    details=dict(local_peaks=peaks,modal_peak=unique[cnt.argmax()].tolist(),modal_support=int(cnt.max()),
                 tie=int(sum(cnt==max(cnt)))>1,runner_up_ratios=ratios,ambiguous_frames=ambiguous,
                 outside_search_frames=outside,excluded_peak_frames=excluded,search_edge_frames=edge,
                 possible_clipping_frames=suspect,max_fraction_at_integer_ceiling=max_rail,
                 max_fraction_at_frame_max=max_high,max_zero_fraction=max_low,negative_intensity=negative,
                 duplicate_frames=n-len(digests),median_sideband_strength=float(np.median(strength)))
    return bands,details,digests


def assess(a,b,k,r,shape=None,search=3,shifts=None,alert=.030,*,
           tilt_bound_rad=None,tilt_source=None,confirm_order_and_sign=False):
    """Inspect recordings. An external bound is a declaration, never an inferred calibration."""
    if not np.isfinite(alert) or alert<=0:raise ValueError('Set a finite positive repeatability alert')
    if (tilt_bound_rad is None)!=(tilt_source is None):
        raise ValueError('Supply both the external tilt bound and its calibration source, or neither.')
    if tilt_bound_rad is not None and (not np.isfinite(tilt_bound_rad) or tilt_bound_rad<0 or not tilt_source.strip()):
        raise ValueError('A finite nonnegative tilt bound and a nonempty source are required.')
    if any(q.ndim!=3 or q.dtype.kind not in 'ifu' for q in (a,b)):
        raise ValueError('Expected real intensity stacks with shape (frames, rows, columns)')
    if a.shape[1:]!=b.shape[1:]:raise ValueError('Grid mismatch')
    shape=tuple(shape or a.shape[1:]);check_grid(a.shape[1:],shape,k,r,search)
    if shifts is not None and (shifts.shape!=(len(a),2) or shifts.dtype.kind not in 'iuf' or not np.isfinite(shifts).all()):
        raise ValueError('Shifts need one real finite (row, column) pair per object frame')
    x,da,obj_hashes=sample(a,k,shape,r,search,shifts)
    y,db,ref_hashes=sample(b,k,shape,r,search,None)
    arms=(da,db)
    common=len(obj_hashes & ref_hashes)
    ratio=x[0]*y[0].conj()
    def weak(z):return abs(z)<=max(1.e-15,.20*np.median(abs(z)))
    mask=weak(x[0])|weak(y[0])
    v,res=phase(ratio)
    reasons=[]
    d=np.array(db['modal_peak'])-np.array(da['modal_peak'])
    h,w=shape;yy,xx=np.ogrid[:h,:w]
    bias=rectangle(2*np.pi*(yy*d[0]/h+xx*d[1]/w))
    ramp_per_bin=rectangle(np.broadcast_to(2*np.pi*xx/w,shape))
    support={}
    for name,(rows,cols) in rectangles(shape).items():
        area=mask[rows,cols]
        support[name]=dict(rows=[rows.start,rows.stop],columns=[cols.start,cols.stop],
                           pixels=int(area.size),weak_pixels=int(area.sum()),weak_fraction=float(area.mean()))
    if tilt_bound_rad is None:reasons.append('no_external_tilt_bound')
    elif tilt_bound_rad>=alert:reasons.append('tilt_bound_reaches_alert')
    if not confirm_order_and_sign:reasons.append('unconfirmed_arm_order_and_carrier_sign')
    if common:reasons.append('shared_object_reference_frames')
    if any(z['duplicate_frames'] for z in arms):reasons.append('duplicate_frames_within_stack')
    if any(z['possible_clipping_frames'] for z in arms):reasons.append('possible_clipping')
    if any(z['negative_intensity'] for z in arms):reasons.append('negative_intensities_review_background')
    if not search:reasons.append('peak_search_disabled')
    if np.any(d):reasons.append('different_modal_peaks_keep_one_common_origin')
    if any(z['modal_peak']!=list(k) for z in arms):reasons.append('modal_peak_off_supplied_origin')
    if any(z['tie'] or z['ambiguous_frames'] for z in arms):reasons.append('ambiguous_peak')
    if any(z['outside_search_frames'] for z in arms):reasons.append('competing_peak_outside_search')
    if any(z['excluded_peak_frames'] for z in arms):reasons.append('competing_peak_outside_aperture')
    if any(z['search_edge_frames'] for z in arms):reasons.append('peak_at_search_edge')
    if res:reasons.append('phase_residues_review_unwrap')
    if mask.any():reasons.append('weak_signal_review_mask')
    if any(z['weak_pixels'] for z in support.values()):reasons.append('weak_measurement_region')
    unsupported=any(z['weak_pixels']==z['pixels'] for z in support.values())
    if unsupported:reasons.append('no_usable_phase')
    if shifts is None:reasons.append('no_spatial_alignment_supplied')
    elif (np.any(shifts[:,0]>h//3) or np.any(shifts[:,0]<2*h//3-h)
          or np.any(shifts[:,1]>w//8) or np.any(shifts[:,1]<7*w//8-w)):
        reasons.append('alignment_wraps_measurement_region')
    if min(z['median_sideband_strength'] for z in arms)<.08:reasons.append('weak_sideband')
    def delta(u):
        lift,n=phase(u)
        return dict(contrast_rad=None if unsupported else rectangle(lift),residues=n,
                    rms_rad=float(np.sqrt(np.mean(lift[8:-8,8:-8]**2))))
    paired=None
    if min(len(a),len(b))>=2:
        A,B=x[1:];U,V=y[1:]
        paired={'object':delta(A*B.conj()),'reference':delta(U*V.conj()),'aligned':delta((A*U.conj())*(B*V.conj()).conj()),'swapped':delta((A*V.conj())*(B*U.conj()).conj())}
        if any(z['residues'] for z in paired.values()):reasons.append('split_phase_residues')
        if not unsupported and max(abs(z['contrast_rad']) for z in paired.values())>alert:
            reasons.append('repeatability_alert')
    else:reasons.append('no_disjoint_halves')
    raw=None if unsupported else rectangle(v)
    result=dict(status='diagnostic_only',disposition='withhold' if reasons else 'manual_review_only',
        confidence_claim=False,warnings=reasons,contrast_rad=None if reasons else raw,diagnostic_contrast_rad=raw,
        common_carrier_yx=list(k),aperture_radius_bins=r,search_half_width_bins=search,
        shape_yx=list(shape),object_frames=len(a),reference_frames=len(b),object=da,reference=db,split=paired,
        shared_distinct_frames=common,regions=support,relative_weak_fraction=float(mask.mean()),phase_residues=res,
        separate_peak_ideal_ramp_rad=bias,alert_rad=alert,contrast_rad_per_column_bin=ramp_per_bin,
        alert_equivalent_column_bins=alert/ramp_per_bin,declared_tilt_bound_rad=tilt_bound_rad,
        tilt_source=tilt_source,order_and_sign_confirmed_by_user=bool(confirm_order_and_sign),
        note='A stable fractional tilt can mimic specimen contrast. Arm reversal or a conjugate carrier reverses sign. '
             'Declarations are unverified. No field, dose or uncertainty guarantee.')
    return result,dict(phase_rad=v,gradient_yx=np.stack(np.gradient(v)),weak=mask)

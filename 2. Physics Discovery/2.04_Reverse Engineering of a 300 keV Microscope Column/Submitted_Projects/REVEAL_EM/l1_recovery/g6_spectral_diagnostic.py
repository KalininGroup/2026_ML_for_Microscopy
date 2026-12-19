"""Offline G6 matched-image spectral diagnostics; no refit or acquisition.
Compare original FFT against multi-window, envelope-suppressed alternatives.
Alternative features are hypotheses, not validated replacements.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from g2_image_features import grating

PERIOD=463e-9
def ad(a,b): return float((a-b+45)%90-45)

def spectrum(crop,px,remove_envelope=False):
    a=np.asarray(crop,dtype=float)
    n=a.shape[0]; assert a.shape==(n,n)
    if remove_envelope:
        # Fixed-scale high-pass diagnostic, not a fitted or validated feature.
        a=a-gaussian_filter(a,12.)
    else: a=a-a.mean()
    a*=np.outer(np.hanning(n),np.hanning(n))
    pad=4; size=n*pad; c=size//2
    p=np.abs(np.fft.fftshift(np.fft.fft2(a,s=(size,size))))**2
    # Physical frequency floor of four cycles per original 256-pixel crop.
    f=(np.arange(size)-c)/(size*px)
    radius=np.hypot(f[:,None],f[None,:])
    p[radius<4/(256*px)]=0
    j,i=np.unravel_index(p.argmax(),p.shape)
    peak=p[j,i]
    if peak<=0 or not (0<j<size-1 and 0<i<size-1): return None
    def off(l,m,r):
        d=l-2*m+r
        return float(np.clip(.5*(l-r)/d,-.5,.5)) if d<0 else 0.
    x=(i+off(p[j,i-1],p[j,i],p[j,i+1])-c)/(size*px)
    y=-(j+off(p[j-1,i],p[j,i],p[j+1,i])-c)/(size*px)
    k=np.hypot(x,y)
    # A cross grating should exhibit a second, perpendicular fundamental.
    # Search around the expected rotated frequency, within 12% radial tolerance.
    # Do not force it to exist: report its strength and geometry.
    fx=f[None,:]; fy=-f[:,None]
    mask=(np.hypot(fx+y,fy-x)<=.12*k)
    if mask.any():
        j2,i2=np.unravel_index(np.where(mask,p,0).argmax(),p.shape)
        orth_ratio=float(p[j2,i2]/peak)
        k2=np.hypot(f[i2],f[j2])
        orth_mag=float(1/(k2*PERIOD)) if k2>0 else None
    else: orth_ratio=0.; orth_mag=None
    return dict(magnification=float(1/(k*PERIOD)),rotation_deg=float(np.degrees(np.arctan2(y,x))%90),
                cycles_per_256=float(k*256*px),orthogonal_peak_ratio=orth_ratio,
                orthogonal_magnification=orth_mag,peak_to_median=float(peak/max(float(np.median(p)),np.finfo(float).tiny)))

def moments(a,px):
    a=np.asarray(a,dtype=float); total=a.sum()
    w=a.sum(0); h=a.sum(1)
    x=np.arange(a.shape[1]); y=np.arange(a.shape[0])
    mx=x@w/total; my=y@h/total
    return [float(np.sqrt(((x-mx)**2)@w/total)*px*1000),float(np.sqrt(((y-my)**2)@h/total)*px*1000)]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('run',type=Path); args=ap.parse_args()
    plan=json.loads((args.run/'frozen_plan.json').read_text(encoding='utf-8'))['plan']
    results=json.loads((args.run/'prospective_results.json').read_text(encoding='utf-8'))
    feats=[json.loads(l) for l in (args.run/'features.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    assert len(plan)==len(results)==16 and len(feats)==80
    rows=[]
    for i,(ctx,res) in enumerate(zip(plan,results)):
        assert res['context']==ctx
        row=feats[5*i]; assert row['context']==ctx and row['deflector'] is None
        image=args.run/row['image']
        assert hashlib.sha256(image.read_bytes()).hexdigest()==row['sha256']
        with np.load(image,allow_pickle=False) as z: a=z['image']
        assert a.shape==(2048,2048) and a.sum()>0
        px=float(row['metadata']['pixel_size_m'])
        mid=1024
        old=grating(a[mid-128:mid+128,mid-128:mid+128],px)
        pred=ctx['prediction']
        variants={}
        for n in [256,384,512]:
            b=a[mid-n//2:mid+n//2,mid-n//2:mid+n//2]
            for hp in [False,True]:
                variants[str(n)+('_hp' if hp else '_raw')]=spectrum(b,px,hp)
        responses=[float(np.linalg.norm(r['error'])) for r in res['responses'] if r['valid']]
        out=dict(index=i+1,arm=ctx['split'],commands=ctx['commands'],c3=ctx['c3'],axes=ctx['axes'],
                 predicted_M=pred[0],predicted_angle=pred[1],original_M=old['magnification'],
                 original_angle=old['rotation_mod90_deg'],original_cycles_per_256=256*px/(old['magnification']*PERIOD),
                 original_relative_M_error=float(pred[0]/old['magnification']-1),
                 original_angle_error_deg=ad(pred[1],old['rotation_mod90_deg']),
                 original_peak_to_median=old['peak_to_median_power'],beam_rms_mm=moments(a,px),
                 response_error_norms=responses,alternatives=variants)
        rows.append(out)
        print(json.dumps(out,separators=(',',':'),allow_nan=False),flush=True)
    # Summarize across all contexts, without selecting features by fit error.
    def rms(v): return float(np.sqrt(np.mean(np.square(v)))) if v else None
    summary={}
    for arm in ['A_position','balanced_fixed']:
        rr=[r for r in rows if r['arm']==arm]
        summary[arm]=dict(original_M_RMSE=rms([r['original_relative_M_error'] for r in rr]),
                          original_angle_RMSE=rms([r['original_angle_error_deg'] for r in rr]),
                          below_four_cycles=sum(r['original_cycles_per_256']<4 for r in rr),
                          variants={})
        for key in rr[0]['alternatives']:
            valid=[(r,r['alternatives'][key]) for r in rr if r['alternatives'][key] is not None]
            summary[arm]['variants'][key]=dict(count=len(valid),
                M_RMSE=rms([r['predicted_M']/v['magnification']-1 for r,v in valid]),
                angle_RMSE=rms([ad(r['predicted_angle'],v['rotation_deg']) for r,v in valid]),
                median_orthogonal_ratio=float(np.median([v['orthogonal_peak_ratio'] for r,v in valid])) if valid else None)
    result=dict(new_acquisitions=0,rows=rows,summary=summary,
                limitations='Diagnostic only. Alternative FFT features compared to frozen model predictions, not ground truth; no automatic estimator selection or refit. Four-cycle floor may reject real high-magnification gratings; physical beam and observation model may also be wrong.')
    dest=args.run/'spectral_diagnostic.json'
    dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('SAVED:',dest)
if __name__=='__main__':main()

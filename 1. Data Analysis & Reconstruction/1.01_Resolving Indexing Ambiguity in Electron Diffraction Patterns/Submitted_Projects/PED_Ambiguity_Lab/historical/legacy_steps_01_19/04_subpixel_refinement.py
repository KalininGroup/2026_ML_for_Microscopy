"""Step 04: Gaussian peak refinement. Python 3.11+, NumPy, SciPy, tifffile."""
import argparse,csv,hashlib,io,json,os,sys,zipfile
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import tifffile
from scipy.optimize import least_squares
FIELDS='frame spot_id x_initial_px y_initial_px x_refined_px y_refined_px shift_px sigma_x_px sigma_y_px covariance_xy_px2 sigma_position_px fwhm_x_px fwhm_y_px amplitude background bg_dx bg_dy fit_rms_counts noise_counts snr intensity_model_counts accepted status'.split()
def sound(kind):
    try:
        import winsound
        for hz in {'success':[1000,1500],'warning':[750],'error':[350,350,350]}[kind]:winsound.Beep(hz,220)
    except (ImportError,RuntimeError,OSError):pass
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def atomic(p,s):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(s,encoding='utf-8');os.replace(t,p)
def write_csv(p,rr,fields):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=fields);w.writeheader();w.writerows(rr);atomic(p,b.getvalue())
def model(p,x,y):
    a,cx,cy,sx,sy,b,bx,by=p
    return b+bx*x+by*y+a*np.exp(-.5*((x-cx)/sx)**2-.5*((y-cy)/sy)**2)
def mad(a):return 1.4826*np.median(np.abs(a-np.median(a)))
def fit_spot(im,x0,y0,r=5,max_shift=2.,min_snr=5.,max_unc=.5):
    d=dict(x_initial_px=x0,y_initial_px=y0,accepted=0,status='fit_failed');ix,iy=round(x0),round(y0);h,w=im.shape
    if ix-r<0 or iy-r<0 or ix+r>=w or iy+r>=h:return dict(d,status='edge')
    raw=im[iy-r:iy+r+1,ix-r:ix+r+1]
    if np.issubdtype(raw.dtype,np.integer) and np.any(raw==np.iinfo(raw.dtype).max):return dict(d,status='saturated_dtype_max')
    z=raw.astype(float);y,x=np.mgrid[-r:r+1,-r:r+1].astype(float);edge=(abs(x)==r)|(abs(y)==r);bg=np.median(z[edge]);n0=max(float(mad(z[edge])),1.);cx0=x0-ix;cy0=y0-iy;lim=min(r-1,max_shift+.75)
    p0=[max(z.max()-bg,1.),cx0,cy0,1.2,1.2,bg,0,0];lo=[0,cx0-lim,cy0-lim,.45,.45,-np.inf,-np.inf,-np.inf];hi=[np.inf,cx0+lim,cy0+lim,r/1.5,r/1.5,np.inf,np.inf,np.inf]
    try:
        fit=least_squares(lambda p:(model(p,x,y)-z).ravel(),p0,bounds=(lo,hi),loss='soft_l1',f_scale=n0,max_nfev=120,x_scale='jac');a,cx,cy,sx,sy,b,bx,by=fit.x;res=(model(fit.x,x,y)-z).ravel();noise=max(float(mad(res)),n0,1.)
        # Approximate local covariance conditional on peak model; not total experimental error.
        g=np.exp(-.5*((x-cx)/sx)**2-.5*((y-cy)/sy)**2);J=np.stack([g,a*g*(x-cx)/sx**2,a*g*(y-cy)/sy**2,a*g*(x-cx)**2/sx**3,a*g*(y-cy)**2/sy**3,np.ones_like(x),x,y],axis=-1).reshape(-1,8);J=J*(1+(res/n0)**2)[:,None]**(-.25);norm=np.linalg.norm(J,axis=0);ux=uy=cxy=u=np.nan
        if np.all(norm>0):
            j=J/norm;s=np.linalg.svd(j,compute_uv=False)
            if s[-1]>s[0]*1e-7:
                cov=np.linalg.inv(j.T@j)*noise**2/np.outer(norm,norm);ux,uy=np.sqrt(np.maximum(np.diag(cov)[1:3],0));cxy=cov[1,2];u=np.sqrt(max(np.linalg.eigvalsh(cov[1:3,1:3])))
        xr,yr=ix+cx,iy+cy;shift=np.hypot(xr-x0,yr-y0);snr=a/noise
        status='accepted'
        if not fit.success:status='nonconverged'
        elif shift>max_shift:status='large_shift'
        elif min(sx,sy)<.55 or max(sx,sy)>r/1.5-.05:status='width_bound'
        elif snr<min_snr:status='low_snr'
        elif not np.isfinite(u) or u>max_unc:status='high_uncertainty'
        d.update(x_refined_px=xr,y_refined_px=yr,shift_px=shift,sigma_x_px=ux,sigma_y_px=uy,covariance_xy_px2=cxy,sigma_position_px=u,fwhm_x_px=2.35482*sx,fwhm_y_px=2.35482*sy,amplitude=a,background=b,bg_dx=bx,bg_dy=by,fit_rms_counts=np.sqrt(np.mean(res**2)),noise_counts=noise,snr=snr,intensity_model_counts=2*np.pi*a*sx*sy,accepted=int(status=='accepted'),status=status)
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError):pass
    return {k:(float(v) if np.isfinite(v) else '') if isinstance(v,(float,np.floating)) else v for k,v in d.items()}
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',default='raw.zip');p.add_argument('--results',default='results');p.add_argument('--limit',type=int,default=0);p.add_argument('--radius',type=int,default=5);p.add_argument('--max-shift',type=float,default=2.);p.add_argument('--min-snr',type=float,default=5.);p.add_argument('--max-uncertainty',type=float,default=.5);p.add_argument('--restart',action='store_true');p.add_argument('--no-sound',action='store_true');a=p.parse_args()
    if a.limit<0 or not 3<=a.radius<=15 or min(a.max_shift,a.min_snr,a.max_uncertainty)<=0:p.error('Invalid settings')
    base=Path(a.results);out=base/'step04';out.mkdir(exist_ok=True);cp=out/'checkpoints';cp.mkdir(exist_ok=True);frames=rows(base/'frames.csv');groups=defaultdict(list)
    for row in rows(base/'spots.csv'):groups[row['frame']].append(row)
    sig=dict(version='1.0',raw_sha256=sha(a.raw),frames_sha256=sha(base/'frames.csv'),spots_sha256=sha(base/'spots.csv'),radius=a.radius,max_shift=a.max_shift,min_snr=a.min_snr,max_uncertainty=a.max_uncertainty);man=out/'manifest.json'
    if a.restart:
        for f in cp.glob('*.json'):f.unlink()
    elif man.exists() and json.loads(man.read_text())!=sig:raise RuntimeError('Inputs/settings changed. Back up step04 or use --restart to replace Step 04 only.')
    elif not man.exists() and any(cp.glob('*.json')):raise RuntimeError('Missing manifest; back up step04 before --restart.')
    atomic(man,json.dumps(sig,indent=2));cache={}
    for f in cp.glob('*.json'):
        v=json.loads(f.read_text());cache[v['frame']]=v['spots']
    def publish():
        rr=[];fr=[]
        for f in frames:
            name=f['frame'];v=cache.get(name)
            if v is None:continue
            rr.extend(v);ok=[x for x in v if x['accepted']];fr.append(dict(frame=name,detected=len(v),accepted=len(ok),rejected=len(v)-len(ok),median_sigma_px=float(np.median([x['sigma_position_px'] for x in ok])) if ok else '',median_shift_px=float(np.median([x['shift_px'] for x in ok])) if ok else ''))
        write_csv(out/'refined_spots.csv',rr,FIELDS);write_csv(out/'frame_refinement.csv',fr,['frame','detected','accepted','rejected','median_sigma_px','median_shift_px']);ok=[x for x in rr if x['accepted']];s=dict(frames_processed=len(fr),frames_total=len(frames),spots_total=len(rr),accepted=len(ok),rejected=len(rr)-len(ok),status_counts=dict(Counter(x['status'] for x in rr)),median_sigma_position_px=float(np.median([x['sigma_position_px'] for x in ok])) if ok else None,median_shift_px=float(np.median([x['shift_px'] for x in ok])) if ok else None,warning='Fit uncertainty only; accepted is not proof of diffraction. Model intensity not validated. Detector calibration and direct beam unchanged.')
        atomic(out/'refinement_summary.json',json.dumps(s,indent=2));return s
    publish();target=frames[:a.limit] if a.limit else frames;new=0
    try:
        with zipfile.ZipFile(a.raw) as z:
            for idx,f in enumerate(target):
                name=f['frame']
                if name in cache:continue
                im=tifffile.imread(io.BytesIO(z.read(name)))
                if im.ndim!=2:raise ValueError('Expected 2D TIFF: '+name)
                rr=[dict(frame=name,spot_id=v['spot_id'],**fit_spot(im,float(v['x_px']),float(v['y_px']),a.radius,a.max_shift,a.min_snr,a.max_uncertainty)) for v in groups[name]];atomic(cp/f'{idx+1:06d}.json',json.dumps(dict(frame=name,spots=rr),allow_nan=False));cache[name]=rr;new+=1
                print(f'{idx+1}/{len(target)} | {sum(v["accepted"] for v in rr)}/{len(rr)} fits accepted',flush=True)
                if new%5==0:publish()
    except KeyboardInterrupt:print('Interrupted. Completed frames saved. Rerun to resume.');return
    finally:s=publish()
    print(json.dumps(s,indent=2))
    if not a.no_sound:sound('warning' if s['rejected'] else 'success')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise

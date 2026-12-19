"""Integrate raw TIFF intensities for the Step 10 common reflection set.
No branch selection, symmetry merging, scaling or absolute detector calibration.
"""
import argparse,csv,hashlib,io,json,os,sys,zipfile
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import tifffile

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8');os.replace(t,p)
def table(p,rows):
    if not rows:raise RuntimeError('No rows to write: '+str(p))
    t=p.with_suffix('.tmp')
    with t.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(t,p)
def sound(kind):
    try:
        import winsound
        for f in {'success':[900,1400],'warning':[650,650],'error':[350,350,350]}[kind]:winsound.Beep(f,180)
    except (ImportError,OSError,RuntimeError):pass
def xy(r,refined=True):return np.array([float(r['x_refined_px' if refined else 'x_px']),float(r['y_refined_px' if refined else 'y_px'])])
def grouped(rows):
    d=defaultdict(list)
    for r in rows:d[r['frame']].append(r)
    return d
def weights(X,Y,r):
    # 5x5 fractional pixel aperture. X,Y measured from refined centroid.
    w=np.zeros_like(X,dtype=float)
    for dx in np.arange(-.4,.41,.2):
        for dy in np.arange(-.4,.41,.2):w+=((X+dx)**2+(Y+dy)**2<=r*r)
    return w/25

def integrate(im,p,neighbors,beam,r,sat=None):
    empty=dict(intensity_counts=None,sigma_bg_counts=None,snr_bg=None,raw_sum_counts=None,background_sum_counts=None,background_sigma_pixel=None,aperture_area_px=None,background_pixels=0,large_aperture_counts=None,aperture_change_fraction=None,nearest_peak_px=None,flags='',usable=0)
    x,y=p;outer=r+5;inner=r+2;large=r+1
    near=float(np.min(np.linalg.norm(neighbors-p,axis=1))) if len(neighbors) else None
    empty['nearest_peak_px']=near
    def fail(flag):return dict(empty,flags=flag)
    if not np.isfinite(p).all():return fail('invalid_centroid')
    if np.floor(x-outer)<0 or np.floor(y-outer)<0 or np.ceil(x+outer)>=im.shape[1] or np.ceil(y+outer)>=im.shape[0]:return fail('edge')
    if np.linalg.norm(p-beam)<outer+5:return fail('central_beam')
    if near is not None and near<2*r:return fail('overlapping_apertures')
    ix=np.arange(int(np.floor(x-outer)),int(np.ceil(x+outer))+1);iy=np.arange(int(np.floor(y-outer)),int(np.ceil(y+outer))+1)
    xx,yy=np.meshgrid(ix,iy);X=xx-x;Y=yy-y;dist=np.hypot(X,Y);z=im[np.ix_(iy,ix)].astype(float)
    w=weights(X,Y,r);w2=weights(X,Y,large);bg=(dist>=inner)&(dist<=outer)&np.isfinite(z)
    for q in neighbors:
        if np.linalg.norm(q-p)<=outer+r+2:bg &= ((xx-q[0])**2+(yy-q[1])**2>(r+1)**2)
    if sat is not None:bg &= z<sat
    if not np.isfinite(z[w>0]).all():return fail('nonfinite_signal')
    if sat is not None and np.any(z[w>0]>=sat):return fail('saturated_aperture')
    A=np.stack([np.ones_like(X),X,Y],axis=-1);keep=bg.copy()
    for _ in range(5):
        if keep.sum()<24 or np.linalg.matrix_rank(A[keep])<3:return fail('insufficient_background')
        coef=np.linalg.lstsq(A[keep],z[keep],rcond=None)[0];res=z-A@coef;med=np.median(res[keep]);mad=1.4826*np.median(np.abs(res[keep]-med));noise=max(float(mad),.5);new=keep&(np.abs(res-med)<=3.5*noise)
        if np.array_equal(new,keep):break
        keep=new
    if keep.sum()<24 or np.linalg.matrix_rank(A[keep])<3:return fail('insufficient_background')
    coef=np.linalg.lstsq(A[keep],z[keep],rcond=None)[0];plane=A@coef;res=z[keep]-plane[keep];noise=max(.5,float(1.4826*np.median(np.abs(res-np.median(res)))))
    # Background noise and estimated plane variance only; not calibrated shot noise.
    j=np.sum(A*w[...,None],axis=(0,1));cov=np.linalg.pinv(A[keep].T@A[keep]);sig=float(noise*np.sqrt(np.sum(w*w)+j@cov@j));raw=float(np.sum(z[w>0]*w[w>0]));back=float(np.sum(plane*w));I=raw-back;snr=I/sig
    I2=None;change=None;flags=[]
    if near is not None and near<2*large:flags.append('large_aperture_overlap')
    elif not np.isfinite(z[w2>0]).all() or (sat is not None and np.any(z[w2>0]>=sat)):flags.append('large_aperture_invalid')
    else:
        I2=float(np.sum((z-plane)[w2>0]*w2[w2>0]));change=(I2-I)/max(abs(I),sig)
        if abs(change)>.25:flags.append('aperture_sensitive')
    if I<=0:flags.append('nonpositive')
    if snr<3:flags.append('low_snr')
    return dict(intensity_counts=I,sigma_bg_counts=sig,snr_bg=snr,raw_sum_counts=raw,background_sum_counts=back,background_sigma_pixel=noise,aperture_area_px=float(w.sum()),background_pixels=int(keep.sum()),large_aperture_counts=I2,aperture_change_fraction=change,nearest_peak_px=near,flags=';'.join(flags) or 'ok',usable=int(not flags))

def selftest():
    y,x=np.mgrid[:81,:81];p=np.array([40.3,39.7]);im=50+.1*x-.2*y+100*np.exp(-((x-p[0])**2+(y-p[1])**2)/(2*1.3**2));r=5.;v=integrate(im,p,np.empty((0,2)),np.array([0,0]),r);truth=2*np.pi*100*1.3**2
    assert abs(v['intensity_counts']/truth-1)<.015, v
    assert integrate(im,p,np.array([[43,40]]),np.array([0,0]),r)['flags']=='overlapping_apertures'
    assert integrate(im,np.array([3,3]),np.empty((0,2)),np.array([0,0]),r)['flags']=='edge'
    return {'gaussian_truth_counts':truth,'integrated_counts':v['intensity_counts'],'relative_error':v['intensity_counts']/truth-1,'overlap_rejected':True,'edge_rejected':True}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--raw',default='raw.zip');ap.add_argument('--results',default='results');ap.add_argument('--allow-partial',action='store_true');ap.add_argument('--radius',type=float,default=0,help='fixed aperture radius in pixels, 0 selects 1.25 x median FWHM per frame, clipped 3 to 6');ap.add_argument('--saturation',type=float,default=None,help='known detector saturation threshold in raw counts');ap.add_argument('--no-sound',action='store_true');a=ap.parse_args()
    if a.radius and not 2<=a.radius<=10:ap.error('radius must be 0 or 2 to 10')
    if a.saturation is not None and a.saturation<=0:ap.error('saturation must be positive')
    base=Path(a.results);out=base/'step13';out.mkdir(exist_ok=True);paths={k:base/v for k,v in dict(frames='frames.csv',ori='step07/frame_orientation.csv',old='step07/orientation_spots.csv',val='step09b/reflection_validation.csv',vf='step09b/frame_validation.csv',vm='step09b/manifest.json',meta='step02/reciprocal_summary.json',om='step07/manifest.json',nodes='step10/frame_connectivity.csv',cm='step10/manifest.json',spots='spots.csv',ref='step04/refined_spots.csv',weak='step09/weak_reflections.csv',wm='step09/manifest.json',m11='step11/manifest.json',m12='step12/manifest.json',globalcsv='step12/frame_global_ambiguity.csv',globalsummary='step12/global_ambiguity_summary.json').items()};hashes={k:sha(v) for k,v in paths.items()};hashes['raw']=sha(Path(a.raw));m12=json.loads(paths['m12'].read_text());wm=json.loads(paths['wm'].read_text())
    for k,v in m12['inputs'].items():
        if hashes.get(k)!=v:raise RuntimeError('Step 12 input changed: '+k)
    if hashes['m11']!=m12['step11_manifest']:raise RuntimeError('Step 11 manifest changed')
    if m12['settings'].get('allow_partial') and not a.allow_partial:raise RuntimeError('Complete Step 12 first (or --allow-partial for pilot)')
    # Check raw archive and detection tables against Step 09 manifest using path-independent suffixes.
    win={k.replace('\\','/'):v for k,v in wm['inputs'].items()}
    for key,suffix in [('raw','/'+wm['settings']['raw'].replace(chr(92),'/').split('/')[-1]),('spots','/spots.csv'),('ref','/step04/refined_spots.csv')]:
        suffix=suffix.replace('\\','/');matches=[v for k,v in win.items() if ('/'+k).endswith(suffix)]
        if len(matches)!=1 or matches[0]!=hashes[key]:raise RuntimeError('Step 09 source mismatch: '+key)
    frames={r['frame']:r for r in read(paths['frames'])};nodes=read(paths['nodes']);old=grouped(read(paths['old']));new=grouped(read(paths['val']));spots=grouped(read(paths['spots']));ref=grouped(read(paths['ref']));weak=grouped(read(paths['weak']));glob={int(r['frame']):r['status'] for r in read(paths['globalcsv'])};allrows=[];fr=[]
    test=selftest();print('Synthetic aperture tests passed',flush=True)
    with zipfile.ZipFile(a.raw) as z:
        for n,node in enumerate(nodes,1):
            f=node['frame'];i=int(node['i']);frame=frames[f];beam=np.array([float(frame['center_x_px']),float(frame['center_y_px'])]);im=tifffile.imread(io.BytesIO(z.read(f)))
            if im.ndim!=2 or im.shape!=(int(frame['height']),int(frame['width'])):raise RuntimeError('TIFF shape mismatch: '+f)
            widths=[np.sqrt(float(r['fwhm_x_px'])*float(r['fwhm_y_px'])) for r in ref[f] if r['accepted']=='1'];radius=a.radius or float(np.clip(1.25*np.median(widths) if widths else 4.,3.,6.));sat=a.saturation if a.saturation is not None else (float(np.iinfo(im.dtype).max) if np.issubdtype(im.dtype,np.integer) else None)
            # Use refined centers when available; include unindexed original and recovered peaks in masking.
            refs={r['spot_id']:xy(r) for r in ref[f] if r['accepted']=='1'};neighbors=[refs.get(r['spot_id'],xy(r,False)) for r in spots[f]]+[xy(r) for r in weak[f] if r['status']=='recovered_candidate'];neighbors=np.asarray(neighbors,dtype=float).reshape(-1,2);seen=set();counts=Counter();rows=[]
            for source,rr in [('original',old[f]),('recovered',new[f])]:
                for r in rr:
                    if source=='original' and int(r['B_passes_gate'])!=1:continue
                    if source=='recovered' and (r['status']!='conditionally_consistent' or not(int(r['compatible_A']) and int(r['compatible_B']))):continue
                    h=tuple(int(r[k+'_A']) for k in 'hkl');hB=tuple(int(r[k+'_B']) for k in 'hkl')
                    if h in seen:continue
                    if hB!=(h[2],-h[1],h[0]) or h==(0,0,0):raise RuntimeError('Invalid ambiguity transform')
                    seen.add(h);counts[source]+=1;p=xy(r);other=neighbors[np.linalg.norm(neighbors-p,axis=1)>.75];v=integrate(im,p,other,beam,radius,sat);row=dict(frame=i,filename=f,source=source,spot_id=r.get('spot_id',''),x_px=float(p[0]),y_px=float(p[1]),h_A=h[0],k_A=h[1],l_A=h[2],h_B=hB[0],k_B=hB[1],l_B=hB[2],ambiguity_status=glob.get(i,'not_evaluable'),radius_px=radius,prior_model_counts=float(r['intensity_model_counts']),**v);rows.append(row)
            if counts['original']!=int(node['original']) or counts['recovered']!=int(node['recovered']):raise RuntimeError('Step 10 count mismatch: '+f)
            allrows.extend(rows);fr.append(dict(frame=i,filename=f,original=counts['original'],recovered=counts['recovered'],measured=sum(r['intensity_counts'] is not None for r in rows),usable=sum(r['usable'] for r in rows),radius_px=radius,ambiguity_status=glob.get(i,'not_evaluable')))
            print(f'{n}/{len(nodes)} | frame {i} | measured {fr[-1]["measured"]}/{len(rows)} | quality pass {fr[-1]["usable"]}',flush=True)
    flags=Counter(k for r in allrows for k in r['flags'].split(';'));summary=dict(frames=len(nodes),observations=len(allrows),measured=sum(r['intensity_counts'] is not None for r in allrows),quality_pass=sum(r['usable'] for r in allrows),flags=dict(flags),by_source={s:dict(total=sum(r['source']==s for r in allrows),measured=sum(r['source']==s and r['intensity_counts'] is not None for r in allrows),quality_pass=sum(r['source']==s and r['usable'] for r in allrows)) for s in ['original','recovered']},synthetic=test,warning='Raw background-subtracted aperture counts, no gain/shot-noise, detector response, exposure, Lorentz, partiality or dynamical correction. sigma_bg and SNR are background-only estimates; actual detector saturation unknown unless specified. Quality flags are heuristic. Only common Step 10 subset, no one-sided or unindexed peaks, no final HKL assignment or merging.')
    table(out/'integrated_reflections.csv',allrows);table(out/'frame_intensity.csv',fr);dump(out/'intensity_summary.json',summary);dump(out/'intensity_dashboard.json',dict(summary=summary,frames=fr,reflections=allrows));dump(out/'manifest.json',dict(version='1.0',inputs=hashes,settings=vars(a)));print(json.dumps(summary,indent=2))
    if not a.no_sound:sound('success')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise

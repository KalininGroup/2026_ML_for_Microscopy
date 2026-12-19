"""Metric-only weak-reflection recovery from raw TIFF; conditional on Step 07.
No structure factors, space group or intensity correlation. Both hypotheses are
searched at their common midpoint. Matched-filter scores and negative controls
are diagnostic, not calibrated probabilities. Original outputs are untouched.
"""
import argparse,csv,io,json,os,sys,zipfile,hashlib,importlib.util
from pathlib import Path
from collections import defaultdict,Counter
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(k,'1')
import numpy as np
import tifffile
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
T=np.array([[0,0,1],[0,-1,0],[1,0,0]])
FF='frame status seed_status predicted_tested controls_calibration controls_audit threshold candidates_recovered controls_passed median_score median_sigma_px'.split()
SF='frame h_A k_A l_A h_B k_B l_B pred_A_x_px pred_A_y_px pred_B_x_px pred_B_y_px search_x_px search_y_px separation_px score threshold x_refined_px y_refined_px sigma_position_px snr intensity_model_counts status'.split()
CF='frame x_px y_px score threshold split passed'.split()
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def atomic(p,s):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(s,encoding='utf-8');os.replace(t,p)
def table(p,rr,fields):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=fields);w.writeheader();w.writerows(rr);atomic(p,b.getvalue())
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sound(kind):
    try:
        import winsound
        for f in {'success':[1000,1500],'warning':[750],'error':[350,350,350]}[kind]:winsound.Beep(f,220)
    except (ImportError,OSError,RuntimeError):pass
def tree_distance(p,q):
    return cKDTree(q).query(p)[0] if len(q) else np.full(len(p),np.inf)
def project(H,B,R,D,cal,center,kv,pre,z):
    g=H@B.T@R.T;r=np.linalg.norm(g[:,:2],axis=1);lam=12.2639/np.sqrt(kv*1000*(1+kv*1000/1021997.9));gate=np.abs(g[:,2]+.5*lam*r*r)<=np.sin(np.deg2rad(pre))*r+z
    return (g[:,:2]@D.T/cal)*[1,-1]+center,gate

def filter_score(im,p,sigma,r=5):
    # Fixed fractional-center Gaussian template; remove a local planar background.
    ix,iy=np.rint(p).astype(int);z=im[iy-r:iy+r+1,ix-r:ix+r+1].astype(float)
    if z.shape!=(2*r+1,2*r+1) or not np.isfinite(z).all():return 0.
    y,x=np.mgrid[-r:r+1,-r:r+1];X=np.stack([np.ones_like(x),x,y],-1).reshape(-1,3);t=np.exp(-.5*((x-(p[0]-ix))**2+(y-(p[1]-iy))**2)/sigma**2).ravel();v=z.ravel();t=t-X@np.linalg.lstsq(X,t,rcond=None)[0];v=v-X@np.linalg.lstsq(X,v,rcond=None)[0];norm=np.linalg.norm(t)
    if norm<1e-8:return 0.
    amplitude=np.dot(t,v)/norm**2;res=v-amplitude*t;noise=max(1.,1.4826*np.median(np.abs(res-np.median(res))))
    return float(amplitude*norm/noise)
def controls(mid,origin,excluded,shape,rng,clearance):
    # Each control is at the same radial distance as its target, with azimuth randomized.
    # Exclude all approximate predicted spots, detected peaks and other controls.
    h,w=shape;tr=cKDTree(excluded) if len(excluded) else None;out=[]
    for p in mid:
        radius=np.linalg.norm(p-origin)
        for split in ('calibration','audit'):
            ang=rng.uniform(0,2*np.pi,80);q=origin+radius*np.column_stack([np.cos(ang),np.sin(ang)])
            ok=(q[:,0]>=6)&(q[:,0]<w-6)&(q[:,1]>=6)&(q[:,1]<h-6)
            if tr is not None:ok&=tr.query(q)[0]>clearance
            for v in q[ok]:
                if out and np.min(np.linalg.norm(np.array([u[0] for u in out])-v,axis=1))<clearance:continue
                out.append((v,split));break
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--raw',default='raw.zip');ap.add_argument('--results',default='results');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--allow-partial',action='store_true');ap.add_argument('--score-min',type=float,default=5.);ap.add_argument('--min-snr',type=float,default=3.);ap.add_argument('--max-separation',type=float,default=2.);ap.add_argument('--clearance',type=float,default=8.);ap.add_argument('--min-controls',type=int,default=20);ap.add_argument('--restart',action='store_true');ap.add_argument('--no-sound',action='store_true');a=ap.parse_args()
    if a.limit<0 or min(a.score_min,a.min_snr,a.max_separation,a.clearance,a.min_controls)<=0:ap.error('Invalid settings')
    b=Path(a.results);out=b/'step09';out.mkdir(parents=True,exist_ok=True);cp=out/'checkpoints';cp.mkdir(exist_ok=True)
    inputs=[b/x for x in ['frames.csv','spots.csv','step02/reciprocal_summary.json','step02/reciprocal_lattice.csv','step04/refined_spots.csv','step07/frame_orientation.csv','step07/manifest.json']]
    for p in inputs:
        if not p.exists():raise FileNotFoundError(f'Missing {p}; complete Step 07 first')
    # Reuse our own tested Step 04 fitter, not code from the colleague's notebooks.
    fitpath=Path(__file__).resolve().parent/'04_subpixel_refinement.py'
    if not fitpath.exists():raise FileNotFoundError('Place this script next to 04_subpixel_refinement.py')
    spec=importlib.util.spec_from_file_location('step04',fitpath);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    frames=read(inputs[0]);old=defaultdict(list);ref=defaultdict(list)
    for s in read(inputs[1]):old[s['frame']].append([float(s['x_px']),float(s['y_px'])])
    for s in read(inputs[4]):
        if s['accepted']=='1':ref[s['frame']].append(s)
    ori={x['frame']:x for x in read(inputs[5])};meta=json.loads(inputs[2].read_text());B=np.asarray(meta['reciprocal_basis_columns_A^-1']);cal=meta['calibration_A^-1_per_px'];H=np.array([[int(x[k]) for k in 'hkl'] for x in read(inputs[3])]);prior=json.loads(inputs[6].read_text())['settings'];D=np.array(prior['detector_matrix']);H2=H@T.T
    if len(ori)!=len(frames) and not a.allow_partial:raise RuntimeError('Finish Step 07 first. --allow-partial is for a separate pilot.')
    sig=dict(version='1.0',inputs={str(p):sha(p) for p in inputs+[Path(a.raw),fitpath]},settings={k:v for k,v in vars(a).items() if k not in ('limit','restart','no_sound','allow_partial')});man=out/'manifest.json'
    if a.restart:
        for p in cp.glob('*.json'):p.unlink()
    elif man.exists() and json.loads(man.read_text())!=sig:raise RuntimeError('Inputs/settings changed; use --restart to recalculate Step 09 only.')
    atomic(man,json.dumps(sig,indent=2));cache={}
    for p in cp.glob('*.json'):
        v=json.loads(p.read_text());cache[v['frame']['frame']]=v
    def publish():
        v=[cache[f['frame']] for f in frames if f['frame'] in cache];fr=[x['frame'] for x in v];sp=[s for x in v for s in x['spots']];co=[s for x in v for s in x['controls']];table(out/'frame_recovery.csv',fr,FF);table(out/'weak_reflections.csv',sp,SF);table(out/'negative_controls.csv',co,CF)
        n=sum(x['predicted_tested'] for x in fr if x['status']=='searched');audit=sum(x['controls_audit'] for x in fr if x['status']=='searched');rec=sum(x['candidates_recovered'] for x in fr);fp=sum(x['controls_passed'] for x in fr);s=dict(frames_processed=len(fr),frames_total=len(frames),status_counts=dict(Counter(x['status'] for x in fr)),predictions_tested=n,recovered_candidates=rec,audit_controls=audit,audit_controls_passed=fp,target_pass_rate=rec/n if n else None,control_pass_rate=fp/audit if audit else None,warning='Candidate peaks conditional on Step 07; not validated HKLs. Radially matched off-lattice controls are imperfect, not an FDR guarantee. No A/B decisions. Existing Step 01 spots excluded. Approximate PED gate, assumed voltage inherited. No intensity matching across frames.');atomic(out/'recovery_summary.json',json.dumps(s,indent=2,allow_nan=False));return s
    publish();target=[(i,f) for i,f in enumerate(frames,1) if f['frame'] in ori];target=target[:a.limit] if a.limit else target
    try:
        with zipfile.ZipFile(a.raw) as z:
            for i,f in target:
                name=f['frame'];r=ori[name]
                if name in cache:continue
                v=dict(frame=name,status='no_reliable_seed',seed_status=r['status'],predicted_tested=0,controls_calibration=0,controls_audit=0,threshold=None,candidates_recovered=0,controls_passed=0,median_score=None,median_sigma_px=None);sp=[];co=[]
                # Begin with the more defensible seeds only; no claiming recovery on wrong orientation.
                if r['status']=='candidate_indexed' and r['orientation_A_crystal_to_lab'] and r['orientation_B_crystal_to_lab']:
                    im=tifffile.imread(io.BytesIO(z.read(name)));origin=np.array([float(f['center_x_px']),float(f['center_y_px'])]);hh,ww=im.shape
                    R=[np.array(json.loads(r[f'orientation_{s}_crystal_to_lab'])) for s in 'AB'];C=[origin+[float(r[f'center_dx_{s}_px']),float(r[f'center_dy_{s}_image_px'])] for s in 'AB'];p1,g1=project(H,B,R[0],D,cal,C[0],prior['kv'],prior['precession'],prior['z_margin']);p2,g2=project(H2,B,R[1],D,cal,C[1],prior['kv'],prior['precession'],prior['z_margin']);mid=(p1+p2)/2;sep=np.linalg.norm(p1-p2,axis=1);existing=np.array(old[name]+[[float(s['x_refined_px']),float(s['y_refined_px'])] for s in ref[name]]).reshape(-1,2)
                    def inside(p):return (p[:,0]>=6)&(p[:,0]<ww-6)&(p[:,1]>=6)&(p[:,1]<hh-6)
                    eligible=g1&g2&inside(p1)&inside(p2)&(sep<=a.max_separation)&(np.linalg.norm(mid-origin,axis=1)>20)&(tree_distance(mid,existing)>a.clearance)
                    # Exclude projected overlaps in either branch (other HKLs); no double counting.
                    for p,g in ((p1,g1),(p2,g2)):
                        ids=np.flatnonzero(g);dist=cKDTree(p[ids]).query(p[ids],k=2)[0][:,1];eligible[ids[dist<a.clearance]]=False
                    ids=np.flatnonzero(eligible);excluded=np.vstack([p1[g1],p2[g2],existing,origin[None,:]]);sigma=float(np.clip(np.median([np.sqrt(float(s['fwhm_x_px'])*float(s['fwhm_y_px']))/2.35482 for s in ref[name]]) if ref[name] else 1.2,.7,2.5));rng=np.random.default_rng(9223+i);ct=controls(mid[ids],origin,excluded,im.shape,rng,a.clearance);scores=[filter_score(im,p,sigma) for p,_ in ct];cs=[s for s,(_,split) in zip(scores,ct) if split=='calibration'];audit=[s for s,(_,split) in zip(scores,ct) if split=='audit'];threshold=max(a.score_min,float(np.quantile(cs,.99))) if cs else a.score_min
                    v.update(status='searched' if min(len(cs),len(audit))>=a.min_controls else 'insufficient_controls',predicted_tested=len(ids),controls_calibration=len(cs),controls_audit=len(audit),threshold=threshold)
                    # Both targets and audit controls use exactly the same filter and fit gate.
                    def fit(p,score):
                        if score<threshold:return {},False
                        q=mod.fit_spot(im,*map(float,p),r=5,max_shift=1.5,min_snr=a.min_snr,max_unc=.5);return q,q.get('accepted')==1
                    for j in ids:
                        p=mid[j];score=filter_score(im,p,sigma);q,ok=fit(p,score) if v['status']=='searched' else ({},False);s=dict(frame=name,**dict(zip(('h_A','k_A','l_A','h_B','k_B','l_B'),map(int,np.r_[H[j],H2[j]]))),pred_A_x_px=p1[j,0],pred_A_y_px=p1[j,1],pred_B_x_px=p2[j,0],pred_B_y_px=p2[j,1],search_x_px=p[0],search_y_px=p[1],separation_px=sep[j],score=score,threshold=threshold,status='recovered_candidate' if ok else ('below_threshold' if score<threshold else q.get('status','insufficient_controls')))
                        for k in ('x_refined_px','y_refined_px','sigma_position_px','snr','intensity_model_counts'):s[k]=q.get(k,'')
                        sp.append(s)
                    for (p,split),score in zip(ct,scores):
                        ok=fit(p,score)[1] if split=='audit' and v['status']=='searched' else False;co.append(dict(frame=name,x_px=p[0],y_px=p[1],score=score,threshold=threshold,split=split,passed=int(ok)))
                    good=[s for s in sp if s['status']=='recovered_candidate'];v.update(candidates_recovered=len(good),controls_passed=sum(s['passed'] for s in co),median_score=float(np.median([s['score'] for s in good])) if good else None,median_sigma_px=float(np.median([s['sigma_position_px'] for s in good])) if good else None)
                value=dict(frame=v,spots=sp,controls=co);atomic(cp/f'{i:06d}.json',json.dumps(value,allow_nan=False));cache[name]=value;print(f'{i}/{len(frames)} | {v["status"]} | recovered {v["candidates_recovered"]}/{v["predicted_tested"]} | audit {v["controls_passed"]}/{v["controls_audit"]}',flush=True)
                if i%5==0:publish()
    except KeyboardInterrupt:print('Interrupted; completed patterns saved. Rerun to resume.');return
    finally:s=publish()
    print(json.dumps(s,indent=2));
    if not a.no_sound:sound('warning' if not s['recovered_candidates'] or s['audit_controls_passed'] else 'success')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise

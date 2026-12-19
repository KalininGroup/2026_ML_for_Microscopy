"""Step 07 — metric-only multistart orientation refinement.
Run from project root. Uses accepted Step 04 peaks and Step 05 orientation seeds.
No atomic positions, space group, simulated intensities or experimental intensity matching.
"""
import argparse, csv, io, json, hashlib, os, sys, traceback
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(key,"1")
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from scipy.optimize import linear_sum_assignment, least_squares
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
T=np.array([[0,0,1],[0,-1,0],[1,0,0]])
FF='frame status baseline_status detected accepted matched fraction_accepted fraction_detected baseline_matched baseline_rms_px rms_A_px rms_B_px delta_B_minus_A_px B_all_pass_gate common_with_baseline baseline_common_rms_refined_px new_common_rms_px orientation_A_crystal_to_lab orientation_B_crystal_to_lab center_dx_A_px center_dy_A_image_px center_dx_B_px center_dy_B_image_px holdout_n holdout_baseline_matched holdout_new_matched holdout_baseline_penalized_px holdout_new_penalized_px'.split()
SF='frame spot_id h_A k_A l_A h_B k_B l_B x_refined_px y_refined_px pred_A_x_px pred_A_y_px pred_B_x_px pred_B_y_px sigma_position_px residual_A_px residual_B_px B_passes_gate intensity_model_counts'.split()
def read(p):
    with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def atomic(p,s):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(s,encoding='utf-8');os.replace(tmp,p)
def table(p,rr,fields):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=fields);w.writeheader();w.writerows(rr);atomic(p,b.getvalue())
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sound(kind):
    try:
        import winsound
        for hz in {'success':[1000,1500],'warning':[750],'error':[350,350,350]}[kind]:winsound.Beep(hz,220)
    except (ImportError,OSError,RuntimeError):pass
def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2))) if len(x) else None
class Engine:
    def __init__(self,B,H,cal,a):
        self.D=np.asarray(getattr(a,"detector_matrix",np.eye(2)));self.B=B;self.H=H;self.G=H@B.T;self.cal=cal;self.a=a
        self.lam=12.2639/np.sqrt(a.kv*1000*(1+a.kv*1000/1021997.9));self.rock=np.sin(np.deg2rad(a.precession));u,_,v=np.linalg.svd(B@T@np.linalg.inv(B));self.Q=u@v
    def gate(self,p):
        r=np.linalg.norm(p[:,:2],axis=1);return np.abs(p[:,2]+.5*self.lam*r*r)<=self.rock*r+self.a.z_margin
    def assign(self,R,o,q,sig,tol=None):
        tol=self.a.tol_px if tol is None else tol
        p=self.G@R.T;xy=p[:,:2]@self.D.T/self.cal+o
        valid=self.gate(p)&np.all(xy>=q.min(axis=0)-tol,axis=1)&np.all(xy<=q.max(axis=0)+tol,axis=1)
        ids=np.flatnonzero(valid);n=len(q)
        if not len(ids):return np.empty(0,int),np.empty(0,int)
        d=cdist(q,xy[ids]);keep=np.any(d<=tol,axis=0);ids=ids[keep];d=d[:,keep];m=len(ids)
        # Private dummy for each observation; unmatched cost equals its geometric gate.
        C=np.full((n,m+n),1e12);C[:,:m]=np.where(d<=tol,(d/sig[:,None])**2,1e12);C[np.arange(n),m+np.arange(n)]=(tol/sig)**2
        i,j=linear_sum_assignment(C);good=j<m;return i[good],ids[j[good]]
    def fit(self,R,o,q,sig,h):
        G=h@self.B.T;m=self.a.center_px
        def fun(x):
            rot=Rotation.from_rotvec(x[:3]).as_matrix()@R;p=G@rot.T;r=np.linalg.norm(p[:,:2],axis=1);z=np.maximum(np.abs(p[:,2]+.5*self.lam*r*r)-self.rock*r-self.a.z_margin,0)/self.cal
            return np.r_[((p[:,:2]@self.D.T/self.cal+x[3:]-q)/sig[:,None]).ravel(),z/sig, x[3:]*.15]
        opt=least_squares(fun,np.r_[np.zeros(3),np.clip(o,-m,m)],bounds=([-0.08]*3+[-m]*2,[.08]*3+[m]*2),loss='soft_l1',max_nfev=45)
        return Rotation.from_rotvec(opt.x[:3]).as_matrix()@R,opt.x[3:]
    def refine(self,R,o,q,sig,wide=False):
        best=None
        for it in range(self.a.iterations+1):
            i,j=self.assign(R,o,q,sig);h=self.H[j];pred=(h@self.B.T@R.T)[:,:2]@self.D.T/self.cal+o;e=np.linalg.norm(pred-q[i],axis=1)
            # Same objective as assignment (including the dummy penalty), on all accepted spots.
            un=np.ones(len(q),bool);un[i]=False;cost=float(np.sum((e/sig[i])**2)+np.sum((self.a.tol_px/sig[un])**2))
            if best is None or cost<best[0]:best=(cost,R.copy(),o.copy(),i,h)
            if it==self.a.iterations:break
            if wide and it==0:
                i,j=self.assign(R,o,q,sig,self.a.capture_px);h=self.H[j]
            if len(i)<4:break
            R,o=self.fit(R,o,q[i],sig[i],h)
        return best
    def search(self,seed,off,q,sig):
        options=[self.refine(seed,off,q,sig),self.refine(seed@self.Q.T,off,q,sig,True)]
        for ax in (0,1):
            for sign in (-1,1):
                v=np.zeros(3);v[ax]=sign*np.deg2rad(self.a.perturb_deg)
                options.append(self.refine(Rotation.from_rotvec(v).as_matrix()@seed,off,q,sig,True))
        return min(options,key=lambda v:v[0])
    def holdout(self,R,o,q,sig):
        i,j=self.assign(R,o,q,sig);e=np.linalg.norm((self.G[j]@R.T)[:,:2]@self.D.T/self.cal+o-q[i],axis=1)
        return len(i),float(np.sqrt((np.sum(e**2)+(len(q)-len(i))*self.a.tol_px**2)/len(q)))
    def pair(self,seed,off,q,sig):
        # Optimize both pseudo-related seeds independently, retain best assignment objective.
        options=[self.search(seed,off,q,sig)]
        _,R,o,i,h=min(options,key=lambda v:v[0]);h2=h@T.T;R2=R@self.Q.T;o2=o.copy()
        if len(i)>=4:R2,o2=self.fit(R2,o2,q[i],sig[i],h2)
        p=h@self.B.T@R.T;p2=h2@self.B.T@R2.T;xy=p[:,:2]@self.D.T/self.cal+o;xy2=p2[:,:2]@self.D.T/self.cal+o2;e=np.linalg.norm(xy-q[i],axis=1);e2=np.linalg.norm(xy2-q[i],axis=1);g2=self.gate(p2)&(e2<=self.a.tol_px)
        return R,o,i,h,xy,e,R2,o2,h2,xy2,e2,g2

def choose_cal(b,cal,n,mode):
    p=b/'step06/calibration_summary.json';D=np.eye(2)
    if mode=='nominal' or not p.exists():return D,'Nominal: requested or calibration missing'
    s=json.loads(p.read_text());v=s.get('validation_median',{});why=[]
    if s.get('step05_processed')!=n or s.get('frames_total')!=n:why.append('partial calibration')
    if p.stat().st_mtime<(b/'step05/frame_assignment.csv').stat().st_mtime:why.append('calibration older than Step 05')
    if abs(s.get('nominal_calibration',0)-cal)>1e-10:why.append('scale mismatch')
    if s.get('train',0)<20 or s.get('test',0)<10:why.append('small calibration sample')
    for k in 'AB':
        if not s.get('diagnostics_'+k,{}).get('converged'):why.append(k+' not converged')
        if not v.get('corrected_'+k+'_rms_px',float('inf'))<v.get('nominal_'+k+'_rms_px',0):why.append(k+' held-out RMS did not improve')
    if s.get('branch_parameter_difference_norm',1)>.0015:why.append('branch sensitivity')
    if why:return D,'Nominal: '+', '.join(why)
    D=np.asarray(s['fit_A']['matrix'],float)
    if D.shape!=(2,2) or not np.isfinite(D).all() or not np.allclose(D,D.T) or np.linalg.eigvalsh(D).min()<=0:raise ValueError('Invalid detector matrix')
    return D,'Provisional Step 06 correction; heuristic acceptance, not independent calibration'

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',default='results');ap.add_argument('--limit',type=int,default=12,help='0 = all frames with Step 05 and 04 results');ap.add_argument('--tol-px',type=float,default=1.75);ap.add_argument('--sigma-floor',type=float,default=.35,help='Added in quadrature; heuristic systematic error floor, not calibrated');ap.add_argument('--kv',type=float,default=200);ap.add_argument('--precession',type=float,default=1);ap.add_argument('--z-margin',type=float,default=.012);ap.add_argument('--center-px',type=float,default=4);ap.add_argument('--iterations',type=int,default=3);ap.add_argument('--allow-partial',action='store_true');ap.add_argument('--calibration',choices=['auto','nominal'],default='auto');ap.add_argument('--perturb-deg',type=float,default=1.5);ap.add_argument('--capture-px',type=float,default=2.5);ap.add_argument('--restart',action='store_true');ap.add_argument('--no-sound',action='store_true');a=ap.parse_args()
    if a.limit<0 or a.iterations<0 or min(a.tol_px,a.sigma_floor,a.kv,a.center_px)<=0:ap.error('Invalid settings')
    b=Path(a.results);out=b/'step07';out.mkdir(exist_ok=True);cp=out/'checkpoints';cp.mkdir(exist_ok=True)
    files=[b/x for x in ['frames.csv','step02/reciprocal_summary.json','step02/reciprocal_lattice.csv','step05/frame_assignment.csv','step05/assigned_spots.csv','step04/frame_refinement.csv','step04/refined_spots.csv']]
    for p in files:
        if not p.exists():raise FileNotFoundError(f'Missing {p}. Complete Steps 03 and 04 first.')
    frames=read(files[0]);meta=json.loads(files[1].read_text());B=np.array(meta['reciprocal_basis_columns_A^-1']);cal=meta['calibration_A^-1_per_px'];H=np.array([[int(v[k]) for k in ('h','k','l')] for v in read(files[2])]);base={v['frame']:v for v in read(files[3])};old=defaultdict(dict);ref=defaultdict(list)
    for v in read(files[4]):old[v['frame']][v['spot_id']]=v
    ready={v['frame']:v for v in read(files[5])}
    for v in read(files[6]):
        if v['accepted']=='1':ref[v['frame']].append(v)
    if len(base)!=len(frames) and not a.allow_partial:raise RuntimeError('Finish Step 05 first.')
    prior=json.loads((b/'step05/manifest.json').read_text())['settings']
    for k in ('kv','precession','z_margin','sigma_floor','center_px','tol_px'):setattr(a,k,prior[k])
    D,note=choose_cal(b,cal,len(base),a.calibration);a.detector_matrix=D.tolist();print(note,flush=True)
    # Snapshot input hashes: a changed Step 04 dataset requires explicit restart; do not run simultaneously.
    sig=dict(version='1.0',inputs={str(p.relative_to(b)):sha(p) for p in files},settings={k:v for k,v in vars(a).items() if k not in ('results','limit','restart','no_sound','allow_partial')});man=out/'manifest.json'
    if a.restart:
        for p in cp.glob('*.json'):p.unlink()
    elif man.exists() and json.loads(man.read_text())!=sig:raise RuntimeError('Input results/settings changed. Finish Step 05, back up results/step07 and rerun with --restart.')
    elif not man.exists() and any(cp.glob('*.json')):raise RuntimeError('Missing manifest; back up and use --restart.')
    atomic(man,json.dumps(sig,indent=2));cache={}
    for p in cp.glob('*.json'):
        v=json.loads(p.read_text());cache[v['frame']['frame']]=v
    eng=Engine(B,H,cal,a);old_a=argparse.Namespace(**vars(a));old_a.detector_matrix=np.eye(2).tolist();oldeng=Engine(B,H,cal,old_a);eligible=[f for f in frames if f['frame'] in ready and f['frame'] in base];target=eligible[:a.limit] if a.limit else eligible
    if not target:raise RuntimeError('No frames have both Step 05 and Step 04 outputs.')
    def publish():
        fr=[cache[f['frame']]['frame'] for f in frames if f['frame'] in cache];sp=[v for f in frames if f['frame'] in cache for v in cache[f['frame']]['spots']];table(out/'frame_orientation.csv',fr,FF);table(out/'orientation_spots.csv',sp,SF)
        cc=[x for x in fr if x.get('common_with_baseline',0)>0];s=dict(frames_processed=len(fr),frames_total=len(frames),frames_available=len(eligible),status_counts=dict(Counter(x['status'] for x in fr)),baseline_candidates_same_frames=sum(x['baseline_status']=='candidate_indexed' for x in fr),matched_total=sum(x.get('matched',0) for x in fr),median_rms_A_px=float(np.median([x['rms_A_px'] for x in fr if x.get('rms_A_px') is not None])) if any(x.get('rms_A_px') is not None for x in fr) else None,common_spots_comparison_frames=len(cc),median_baseline_common_rms_px=float(np.median([x['baseline_common_rms_refined_px'] for x in cc])) if cc else None,median_new_common_rms_px=float(np.median([x['new_common_rms_px'] for x in cc])) if cc else None,warning='Local seed refinement only. A/B labels local, common-spot error is geometric, not independent validation. No ambiguity resolved or global calibration. Uncertainty floor and 200 kV default are assumptions. Intensity model unvalidated.')
        cv=[r for r in fr if r.get('holdout_n',0)>0];s.update(calibration_note=note,detector_matrix=D.tolist(),holdout_frames=len(cv),median_baseline_holdout_penalized_px=float(np.median([r['holdout_baseline_penalized_px'] for r in cv])) if cv else None,median_new_holdout_penalized_px=float(np.median([r['holdout_new_penalized_px'] for r in cv])) if cv else None,warning='Conditional holdout: Step 05 seeds already saw all spots; not independent HKL validation. A/B local. No ambiguity resolution. Local search, provisional calibration and uncertainty.');atomic(out/'orientation_summary.json',json.dumps(s,indent=2));return fr,s
    try:
        for ix,f in enumerate(target):
            name=f['frame'];v=base[name];rr=ref[name];n=len(rr);det=int(f['candidate_count']);r=dict(frame=name,baseline_status=v['status'],detected=det,accepted=n,baseline_matched=int(v['matched']),baseline_rms_px=float(v['rms_A_px']) if v['rms_A_px'] else None,matched=0,status='insufficient_refined_spots' if n<8 else 'no_orientation_seed');sp=[]
            if name in cache:continue
            if n>=8 and v['orientation_A_crystal_to_lab'] and not int(f['center_at_edge']):
                c=np.array([float(f['center_x_px']),float(f['center_y_px'])]);xy=np.array([[float(x['x_refined_px']),float(x['y_refined_px'])] for x in rr]);q=(xy-c)*[1,-1];u=np.array([float(x['sigma_position_px']) for x in rr]);sigmas=np.hypot(u,a.sigma_floor);seed=np.array(json.loads(v['orientation_A_crystal_to_lab']));off=np.array([float(v['center_dx_A_px']),-float(v['center_dy_A_image_px'])]);order=np.random.default_rng(2026+ix).permutation(n);test=order[:max(2,n//4)];train=order[max(2,n//4):];basefit=oldeng.refine(seed,off,q[train],sigmas[train]);newfit=eng.search(seed,off,q[train],sigmas[train]);bm,bp=oldeng.holdout(basefit[1],basefit[2],q[test],sigmas[test]);nm,npn=eng.holdout(newfit[1],newfit[2],q[test],sigmas[test]);r.update(holdout_n=len(test),holdout_baseline_matched=bm,holdout_new_matched=nm,holdout_baseline_penalized_px=bp,holdout_new_penalized_px=npn);R,o,i,h,p,e,R2,o2,h2,p2,e2,g2=eng.pair(seed,off,q,sigmas);m=len(i);span=np.linalg.svd((q[i]-q[i].mean(axis=0))*cal,compute_uv=False) if m>=3 else [0,0];ra=rms(e);rb=rms(e2)
                r.update(matched=m,fraction_accepted=m/n,fraction_detected=m/det if det else 0,rms_A_px=ra,rms_B_px=rb,delta_B_minus_A_px=rb-ra if m else None,B_all_pass_gate=int(g2.all()) if m else 0,status='candidate_indexed' if m>=8 and m/det>=.4 and span[1]>.12 else 'low_confidence',orientation_A_crystal_to_lab=json.dumps(R.tolist()),orientation_B_crystal_to_lab=json.dumps(R2.tolist()),center_dx_A_px=float(o[0]),center_dy_A_image_px=float(-o[1]),center_dx_B_px=float(o2[0]),center_dy_B_image_px=float(-o2[1]));ee=[];nn=[]
                for j,k in enumerate(i):
                    s=rr[k];sid=s['spot_id'];a_xy=p[j]*[1,-1]+c;b_xy=p2[j]*[1,-1]+c;sp.append(dict(frame=name,spot_id=sid,**dict(zip(('h_A','k_A','l_A'),map(int,h[j]))),**dict(zip(('h_B','k_B','l_B'),map(int,h2[j]))),x_refined_px=float(xy[k,0]),y_refined_px=float(xy[k,1]),pred_A_x_px=float(a_xy[0]),pred_A_y_px=float(a_xy[1]),pred_B_x_px=float(b_xy[0]),pred_B_y_px=float(b_xy[1]),sigma_position_px=float(u[k]),residual_A_px=float(e[j]),residual_B_px=float(e2[j]),B_passes_gate=int(g2[j]),intensity_model_counts=float(s['intensity_model_counts'])))
                    if sid in old[name]:
                        z=old[name][sid];hh=np.array([int(z[k]) for k in ('h_A','k_A','l_A')]);pp=(hh@B.T@seed.T)[:2]/cal+off;ee.append(float(z['residual_A_px']));nn.append(e[j])
                r.update(common_with_baseline=len(ee),baseline_common_rms_refined_px=rms(ee),new_common_rms_px=rms(nn))
            value=dict(frame=r,spots=sp);atomic(cp/f'{ix+1:06d}.json',json.dumps(value,allow_nan=False));cache[name]=value;print(f'{ix+1}/{len(target)} | {r["status"]} | {r["matched"]}/{n} refined spots',flush=True)
            if (ix+1)%5==0:publish()
    except KeyboardInterrupt:print('Interrupted; rerun same command to resume.');return
    finally:fr,s=publish()
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),layout='constrained');common=[v for v in fr if v.get('common_with_baseline',0)>0];ax[0].scatter([v['baseline_common_rms_refined_px'] for v in common],[v['new_common_rms_px'] for v in common]);lim=max([1.75]+[v['baseline_common_rms_refined_px'] for v in common]+[v['new_common_rms_px'] for v in common]);ax[0].plot([0,lim],[0,lim],'--',color='gray');ax[0].set(xlabel='Step 05 RMS on common spots (px)',ylabel='Step 07 RMS on same observations (px)',title='Geometric fit (not independent validation)');ax[1].scatter([v['detected'] for v in fr],[v['matched'] for v in fr],label='Step 07');ax[1].scatter([v['detected'] for v in fr],[v['baseline_matched'] for v in fr],marker='x',label='Step 05');ax[1].set(xlabel='Initially detected spots',ylabel='Assigned spots',title='Assignment coverage');ax[1].legend();fig.savefig(out/'orientation_comparison.png',dpi=150);plt.close(fig);print(json.dumps(s,indent=2))
    if not a.no_sound:sound('warning' if s['status_counts'].get('candidate_indexed',0)<len(fr) else 'success')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise

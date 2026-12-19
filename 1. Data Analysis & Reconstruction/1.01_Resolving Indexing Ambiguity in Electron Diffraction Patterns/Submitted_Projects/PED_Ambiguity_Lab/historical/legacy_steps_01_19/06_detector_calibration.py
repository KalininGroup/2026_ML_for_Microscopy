"""Step 06: metric-only global detector calibration on fixed Step 05 matches.
Estimate a shared symmetric detector transform, with independent frame rotations
and centers. Hold out entire frames and some reflections in those frames.
This is a provisional self-calibration, not an independent detector standard.
"""
import argparse,csv,json,os,io,traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix

def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def atomic(p,s):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(s,encoding='utf-8');os.replace(tmp,p)
def table(p,rr):
    if not rr:return
    b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr);atomic(p,b.getvalue())
def sound(kind):
    try:
        import winsound
        for hz in {'success':[1000,1500],'warning':[750],'error':[350,350,350]}[kind]:winsound.Beep(hz,220)
    except (ImportError,OSError,RuntimeError):pass

def matrix(t):
    s,u,v=t
    return np.array([[1+s+u,v],[v,1+s-u]])
def rms(v):return float(np.sqrt(np.mean(np.sum(v*v,axis=1))))

def load(base,a):
    meta=json.loads((base/'step02/reciprocal_summary.json').read_text());B=np.array(meta['reciprocal_basis_columns_A^-1']);cal=float(meta['calibration_A^-1_per_px'])
    manifest=json.loads((base/'step05/manifest.json').read_text());settings=manifest['settings'];a.kv=float(settings['kv']);a.precession=float(settings['precession']);a.z_margin=float(settings['z_margin']);a.sigma_floor=float(settings['sigma_floor']);a.center=float(settings['center_px'])
    frames=read(base/'frames.csv');ix={r['frame']:i+1 for i,r in enumerate(frames)};cent={r['frame']:np.array([float(r['center_x_px']),float(r['center_y_px'])]) for r in frames};sp=defaultdict(list)
    for r in read(base/'step05/assigned_spots.csv'):sp[r['frame']].append(r)
    out=[];stage=read(base/'step05/frame_assignment.csv')
    if len(stage)!=len(frames) and not a.allow_partial:raise RuntimeError('Step 05 incomplete. Finish it first (or use --allow-partial for a pilot).')
    for r in stage:
        name=r['frame'];rr=sp[name]
        if r['status']!='candidate_indexed' or len(rr)<a.min_spots or not r['orientation_B_crystal_to_lab']:continue
        q=(np.array([[float(v['x_refined_px']),float(v['y_refined_px'])] for v in rr])-cent[name])*[1,-1]
        if np.linalg.svd(q-q.mean(0),compute_uv=False)[-1]<3:continue
        sigma=np.hypot([float(v['sigma_position_px']) for v in rr],a.sigma_floor)
        d=dict(i=ix[name],name=name,q=q,sigma=sigma,center=cent[name],spot=[v['spot_id'] for v in rr])
        for k in 'AB':
            d[k]=dict(G=np.array([[int(v[f'{h}_{k}']) for h in 'hkl'] for v in rr])@B.T,R=np.array(json.loads(r[f'orientation_{k}_crystal_to_lab'])),o=np.array([float(r[f'center_dx_{k}_px']),-float(r[f'center_dy_{k}_image_px'])]))
        out.append(d)
    return out,cal,len(stage),len(frames)

class Model:
    def __init__(self,a,cal):
        self.a=a;self.cal=cal;self.lam=12.2639/np.sqrt(a.kv*1000*(1+a.kv*1000/1021997.9));self.rock=np.sin(np.deg2rad(a.precession))
    def predict(self,d,k,x,t):
        z=d[k];R=Rotation.from_rotvec(x[:3]).as_matrix()@z['R'];p=z['G']@R.T
        xy=p[:,:2]@matrix(t).T/self.cal+x[3:];r=np.linalg.norm(p[:,:2],axis=1)
        gate=np.maximum(np.abs(p[:,2]+.5*self.lam*r*r)-self.rock*r-self.a.z_margin,0)/self.cal
        return xy,gate,R
    def res(self,d,k,x,t,ids):
        xy,g,_=self.predict(d,k,x,t);sig=d['sigma'][ids];return np.r_[((xy[ids]-d['q'][ids])/sig[:,None]).ravel(),g[ids]/sig]
    def initial(self,d,k):return np.r_[np.zeros(3),np.clip(d[k]['o'],-self.a.center,self.a.center)]
    def bounds(self):return np.array([-.08]*3+[-self.a.center]*2),np.array([.08]*3+[self.a.center]*2)
    def local(self,d,k,t,ids):
        z=least_squares(lambda x:self.res(d,k,x,t,ids),self.initial(d,k),bounds=self.bounds(),loss='soft_l1',max_nfev=70)
        return z.x
    def global_fit(self,ds,k):
        n=len(ds);lo,hi=self.bounds();x0=np.r_[np.zeros(3),np.concatenate([self.initial(d,k) for d in ds])];L=np.r_[[-self.a.max_distortion]*3,np.tile(lo,n)];U=np.r_[[self.a.max_distortion]*3,np.tile(hi,n)]
        count=sum(3*len(d['q']) for d in ds);S=lil_matrix((count,3+5*n),dtype=int);start=0
        for j,d in enumerate(ds):
            end=start+3*len(d['q']);S[start:end,:3]=1;S[start:end,3+5*j:8+5*j]=1;start=end
        def fun(x):return np.concatenate([self.res(d,k,x[3+5*j:8+5*j],x[:3],np.arange(len(d['q']))) for j,d in enumerate(ds)])
        opt=least_squares(fun,x0,bounds=(L,U),jac_sparsity=S.tocsr(),loss='soft_l1',x_scale='jac',max_nfev=self.a.max_nfev,ftol=1e-6,xtol=1e-6,gtol=1e-5)
        # Local identifiability: singular values of global Jacobian after projecting out frame nuisance parameters.
        J=opt.jac;blocks=[];start=0
        for j,d in enumerate(ds):
            end=start+3*len(d['q']);g=J[start:end,:3];l=J[start:end,3+5*j:8+5*j]
            if hasattr(g,'toarray'):g=g.toarray();l=l.toarray()
            blocks.append(g-l@np.linalg.lstsq(l,g,rcond=1e-8)[0]);start=end
        sv=np.linalg.svd(np.vstack(blocks),compute_uv=False)
        return opt.x[:3],dict(converged=bool(opt.success),nfev=opt.nfev,message=opt.message,projected_jacobian_singular_values=sv.tolist(),condition_number=float(sv[0]/max(sv[-1],1e-12)))

def describe(t,cal):
    s,u,v=map(float,t);e=float(np.hypot(u,v));return dict(parameters=[s,u,v],matrix=matrix(t).tolist(),effective_scale_A_inv_per_px=cal/(1+s),scale_change_pct=100*s,ellipticity_pct=100*e,principal_axis_ratio=(1+s+e)/(1+s-e),angle_deg=float(np.degrees(.5*np.arctan2(v,u))) if e>1e-10 else None)

def split(ds,seed):
    rng=np.random.default_rng(seed);order=rng.permutation(len(ds));n=max(2,round(.25*len(ds)));test=set(order[:n]);return [d for i,d in enumerate(ds) if i not in test],[d for i,d in enumerate(ds) if i in test]

def evaluate(m,ds,t,seed):
    rr=[];spots=[]
    for d in ds:
        n=len(d['q']);rng=np.random.default_rng(seed+d['i']);order=rng.permutation(n);test=np.sort(order[:max(2,n//4)]);fit=np.sort(order[max(2,n//4):]);row=dict(pattern=d['i'],frame=d['name'],fit_spots=len(fit),test_spots=len(test))
        for k in 'AB':
            x0=m.local(d,k,np.zeros(3),fit);x1=m.local(d,k,t,fit);p0,g0,_=m.predict(d,k,x0,np.zeros(3));p1,g1,_=m.predict(d,k,x1,t);e0=p0-d['q'];e1=p1-d['q'];row.update({f'nominal_{k}_rms_px':rms(e0[test]),f'corrected_{k}_rms_px':rms(e1[test]),f'corrected_{k}_gate_violations':int(np.sum(g1[test]>1e-6))})
            if k=='A':
                for j in test:
                    spots.append(dict(pattern=d['i'],spot_id=d['spot'][j],x_px=float(d['q'][j,0]),y_lab_px=float(d['q'][j,1]),nominal_dx_px=float(e0[j,0]),nominal_dy_px=float(e0[j,1]),corrected_dx_px=float(e1[j,0]),corrected_dy_px=float(e1[j,1])))
        rr.append(row)
    return rr,spots

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results');p.add_argument('--allow-partial',action='store_true');p.add_argument('--min-spots',type=int,default=10);p.add_argument('--seed',type=int,default=42);p.add_argument('--max-distortion',type=float,default=.02);p.add_argument('--max-nfev',type=int,default=100);p.add_argument('--no-sound',action='store_true');a=p.parse_args()
    if a.min_spots<10 or not 0<a.max_distortion<=.05 or a.max_nfev<1:p.error('Invalid settings')
    base=Path(a.results);out=base/'step06';out.mkdir(exist_ok=True)
    ds,cal,processed,total=load(base,a)
    if len(ds)<5:raise RuntimeError('Need at least five eligible candidate patterns for a pilot; more are required for reliable calibration.')
    train,test=split(ds,a.seed);m=Model(a,cal);print(f'Step 06: {len(ds)} eligible patterns | {len(train)} train | {len(test)} held out',flush=True)
    atomic(out/'progress.json',json.dumps(dict(status='fitting A',eligible=len(ds),train=len(train),test=len(test))))
    tA,diagA=m.global_fit(train,'A');print('A fit:',describe(tA,cal),flush=True)
    atomic(out/'progress.json',json.dumps(dict(status='fitting B sensitivity',eligible=len(ds),train=len(train),test=len(test))))
    tB,diagB=m.global_fit(train,'B');print('B sensitivity:',describe(tB,cal),flush=True)
    atomic(out/'progress.json',json.dumps(dict(status='held-out validation',eligible=len(ds),train=len(train),test=len(test))))
    rr,spots=evaluate(m,test,tA,a.seed);table(out/'validation_frames.csv',rr);table(out/'validation_spots.csv',spots)
    vals={k:float(np.median([r[k] for r in rr])) for k in ['nominal_A_rms_px','corrected_A_rms_px','nominal_B_rms_px','corrected_B_rms_px']}
    diff=float(np.linalg.norm(tA-tB));improve=vals['corrected_A_rms_px']<vals['nominal_A_rms_px'];warning='Provisional self-calibration from fixed, possibly incorrect Step 05 HKL. A/B labels local; all-B fit is only a sensitivity check. Holdout uses known assignments; not independent indexing validation. No correction applied to earlier outputs.'
    s=dict(status='completed',step05_processed=processed,frames_total=total,eligible=len(ds),train=len(train),test=len(test),train_patterns=[d['i'] for d in train],test_patterns=[d['i'] for d in test],nominal_calibration=cal,fit_A=describe(tA,cal),fit_B_sensitivity=describe(tB,cal),diagnostics_A=diagA,diagnostics_B=diagB,branch_parameter_difference_norm=diff,validation_median=vals,heldout_A_rms_improved=improve,settings=vars(a),warning=warning)
    atomic(out/'calibration_summary.json',json.dumps(s,indent=2));atomic(out/'progress.json',json.dumps(dict(status='completed',eligible=len(ds),train=len(train),test=len(test))));print(json.dumps(s,indent=2));
    if not a.no_sound:sound('warning' if len(train)<20 or not improve or not diagA['converged'] or not diagB['converged'] else 'success')
if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('Stopped. Step 05 files unchanged.')
    except Exception:
        traceback.print_exc()
        if '--no-sound' not in __import__('sys').argv:sound('error')
        raise SystemExit(1)

"""Step 12: metric-only shared-detector profile, conditional A/B preferences.
No intensity matching, atoms, space group or strain. Linearized local rotation/center
nuisance parameters, common bounded detector correction, cross-frame stress test.
Not a final HKL validation; no connectivity-based branch forcing.
"""
import argparse, csv, hashlib, json, os, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

T=np.array([[0,0,1],[0,-1,0],[1,0,0]])
# M = I + scale*I + ellipticity*diag(1,-1) + shear*[[0,1],[1,0]]
E=np.array([[[1,0],[0,1]],[[1,0],[0,-1]],[[0,1],[1,0]]],float)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,allow_nan=False,indent=2),encoding='utf8');os.replace(t,p)
def table(p,rows):
    if not rows:return
    t=p.with_suffix('.tmp')
    with t.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(t,p)
def sound(kind):
    try:
        import winsound
        for hz in {'success':[1000,1500],'warning':[750],'error':[350]*3}[kind]:winsound.Beep(hz,220)
    except (ImportError,OSError,RuntimeError):pass

def profile(q,h,B,R,o,D,cal,sig):
    """Whitened profile after eliminating infinitesimal rotation and translation."""
    g=h@B.T@R.T; p=g[:,:2]@D.T/cal; n=len(q)
    J=np.zeros((n,2,5)); K=np.stack([p@e.T for e in E],axis=2)
    for j in range(3):J[:,:,j]=np.cross(np.eye(3)[j],g)[:,:2]@D.T/cal
    J[:,:,3:]=np.eye(2)
    A=(J/sig[:,None,None]).reshape(-1,5); C=(K/sig[:,None,None]).reshape(-1,3)
    y=((q-o-p)/sig[:,None]).ravel(); pinv=np.linalg.pinv(A,rcond=1e-7)
    a=y-A@(pinv@y); L=C-A@(pinv@C)
    return dict(c=float(a@a),b=-2*L.T@a,H=L.T@L,rank=int(np.linalg.matrix_rank(A,tol=np.linalg.svd(A,compute_uv=False)[0]*1e-7)),pinv=pinv,y=y,C=C,q=q,g=g,p=p,o=o,D=D,cal=cal,sig=sig)
def cost(m,d):return float(m['c']+m['b']@d+d@m['H']@d)
def diff(pair):
    a,b=pair;return b['c']-a['c'],b['b']-a['b'],b['H']-a['H']
def bound_delta(pair,width):
    c,b,H=diff(pair)
    # Conservative bound on quadratic over componentwise box; no grid approximation.
    r=float(np.abs(b)@width+np.sum(np.abs(H)*np.outer(width,width)))
    return c-r,c+r

def nonlinear_check(m,d,kv,precession,zmargin,tol):
    v=m['pinv']@(m['y']-m['C']@d); g=m['g']@Rotation.from_rotvec(v[:3]).as_matrix().T
    M=np.eye(2)+np.einsum('i,ijk->jk',d,E); p=g[:,:2]@m['D'].T/m['cal']@M.T+m['o']+v[3:]
    res=np.linalg.norm(m['q']-p,axis=1); c=float(np.sum((res/m['sig'])**2));rad=np.linalg.norm(g[:,:2],axis=1)
    lam=12.2639/np.sqrt(kv*1000*(1+kv*1000/1021997.9)); gate=np.abs(g[:,2]+.5*lam*rad**2)<=np.sin(np.deg2rad(precession))*rad+zmargin
    return dict(cost=c,rms=float(np.sqrt(np.mean(res**2))),rot_deg=float(np.linalg.norm(v[:3])*180/np.pi),center_shift=float(np.linalg.norm(v[3:])),gate_fraction=float(np.mean(gate)),within_tol=float(np.mean(res<=tol)))

def fit_global(pairs,width):
    if not pairs:return np.zeros(3),False
    # Min over local branches at each shared calibration. Multi-start, not certified global.
    c=np.array([[m['c'] for m in pair] for pair in pairs]);b=np.array([[m['b'] for m in pair] for pair in pairs]);H=np.array([[m['H'] for m in pair] for pair in pairs]);
    def f(u):
        d=u*width; v=c+b@d+np.einsum('i,...ij,j->...',d,H,d); idx=np.argmin(v,axis=1); ids=np.arange(len(c)); val=v[ids,idx]; grad=b[ids,idx]+2*np.einsum('nij,j->ni',H[ids,idx],d)
        return float(np.mean(val)),np.mean(grad,axis=0)*width
    starts=[np.zeros(3)]+[np.array([s if j==i else 0 for j in range(3)]) for i in range(3) for s in (-.8,.8)]
    sols=[minimize(f,x,jac=True,method='L-BFGS-B',bounds=[(-1,1)]*3,options={'maxiter':150,'ftol':1e-11}) for x in starts];best=min(sols,key=lambda r:r.fun)
    return best.x*width,bool(best.success)

def synthetic(B,cal):
    # Test the linear profile with exact and near metric, known assignments, no image detection.
    rng=np.random.default_rng(2026); direct=np.linalg.inv(B).T; direct[:,2]*=np.linalg.norm(direct[:,0])/np.linalg.norm(direct[:,2]); eq=np.linalg.inv(direct).T
    rows=[];h=np.array([[i,0,j] for i in range(-6,7) for j in range(-6,7) if i or j]);h=h[rng.choice(len(h),32,replace=False)]
    for name,bb in [('exact_a_equals_c',eq),('reference_metric',B)]:
        u,_,v=np.linalg.svd(bb@T@np.linalg.inv(bb));Q=u@v; R=Rotation.from_euler('x',90,degrees=True).as_matrix();R2=R@Q.T
        for noise in [.05,.1,.35]:
            for dist in [0,.003]:
                counts=Counter()
                for j in range(40):
                    truth=j%2; g=(h@bb.T@R.T if truth==0 else (h@T.T)@bb.T@R2.T); q=g[:,:2]/cal@np.diag([1+dist,1-dist])+rng.normal(0,noise,(len(h),2)); sig=np.full(len(h),noise)
                    pair=[profile(q,hh,bb,rr,np.zeros(2),np.eye(2),cal,sig) for hh,rr in [(h,R),(h@T.T,R2)]]; lo,hi=bound_delta(pair,np.full(3,.003)); sign=1 if lo>9 else -1 if hi< -9 else 0
                    counts['undecided' if not sign else 'correct' if (sign>0)==(truth==0) else 'wrong']+=1
                rows.append(dict(metric=name,noise_px=noise,distortion=dist,trials=40,correct=counts['correct'],wrong=counts['wrong'],unresolved=counts['undecided']))
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',default='results');ap.add_argument('--allow-partial',action='store_true');ap.add_argument('--cal-bound',type=float,default=.003,help='componentwise relative correction bound around Step 07 matrix');ap.add_argument('--sigma-floor',type=float,default=.35);ap.add_argument('--min-delta',type=float,default=9);ap.add_argument('--no-sound',action='store_true');a=ap.parse_args()
    if not 0<a.cal_bound<=.02 or a.sigma_floor<=0 or a.min_delta<=0:ap.error('Invalid bounds')
    base=Path(a.results);out=base/'step12';out.mkdir(exist_ok=True);width=np.full(3,a.cal_bound)
    paths={k:base/v for k,v in dict(frames='frames.csv',ori='step07/frame_orientation.csv',old='step07/orientation_spots.csv',val='step09b/reflection_validation.csv',vf='step09b/frame_validation.csv',vm='step09b/manifest.json',meta='step02/reciprocal_summary.json',om='step07/manifest.json',nodes='step10/frame_connectivity.csv',cm='step10/manifest.json').items()}
    m11=json.loads((base/'step11/manifest.json').read_text());hashes={k:sha(v) for k,v in paths.items()}
    for k,v in hashes.items():
        if m11['inputs'].get(k)!=v:raise RuntimeError('Step 11 input changed: '+k+'; rerun Step 11')
    if m11['settings'].get('allow_partial') and not a.allow_partial:raise RuntimeError('Complete Step 11 first (or --allow-partial for pilot).')
    meta=json.loads(paths['meta'].read_text());B=np.array(meta['reciprocal_basis_columns_A^-1']);cal=float(meta['calibration_A^-1_per_px']);settings=json.loads(paths['om'].read_text())['settings'];D=np.array(settings['detector_matrix']);frames={r['frame']:r for r in read(paths['frames'])};ori={r['frame']:r for r in read(paths['ori'])};nodes=read(paths['nodes']);old=defaultdict(list);new=defaultdict(list)
    for r in read(paths['old']):old[r['frame']].append(r)
    for r in read(paths['val']):new[r['frame']].append(r)
    data=[];skipped=[]
    for node in nodes:
        f=node['frame'];o=ori[f];fr=frames[f];origin=np.array([float(fr['center_x_px']),float(fr['center_y_px'])]);seen=set();rows=[];sources=[]
        for source,rr in [('original',old[f]),('recovered',new[f])]:
            for r in rr:
                if source=='original' and int(r['B_passes_gate'])!=1:continue
                if source=='recovered' and (r['status']!='conditionally_consistent' or not(int(r['compatible_A']) and int(r['compatible_B']))):continue
                h=tuple(int(r[k+'_A']) for k in 'hkl')
                if h in seen:continue
                if tuple(int(r[k+'_B']) for k in 'hkl')!=(h[2],-h[1],h[0]):raise RuntimeError('Unexpected ambiguity operator')
                seen.add(h);rows.append(r);sources.append(source)
        n0=sources.count('original');n=len(rows)
        if n0!=int(node['original']) or n-n0!=int(node['recovered']):raise RuntimeError('Step 10 count mismatch: '+f)
        if n0<6:skipped.append(dict(frame=int(node['i']),status='not_evaluable',reason='fewer than 6 original common spots'));continue
        q=(np.array([[float(r['x_refined_px']),float(r['y_refined_px'])] for r in rows])-origin)*[1,-1]
        sig=np.array([max(float(np.hypot(float(r['sigma_position_px'] if s=='original' else r['sigma_local_px']),a.sigma_floor)),float(r.get('sigma_effective_px') or 0)) for r,s in zip(rows,sources)])
        hs=np.array([[int(r[k+'_A']) for k in 'hkl'] for r in rows]);models=[(hs,np.array(json.loads(o['orientation_A_crystal_to_lab'])),np.array([float(o['center_dx_A_px']),-float(o['center_dy_A_image_px'])])),(hs@T.T,np.array(json.loads(o['orientation_B_crystal_to_lab'])),np.array([float(o['center_dx_B_px']),-float(o['center_dy_B_image_px'])]))]
        def build(n,sig):return [profile(q[:n],h[:n],B,R,c,D,cal,sig[:n]) for h,R,c in models]
        trial=build(n0,sig); dof=max(1,2*n0-max(m['rank'] for m in trial));infl=max(1.,np.sqrt(max(0,min(m['c'] for m in trial))/dof));sig*=infl
        data.append(dict(frame=int(node['i']),name=f,n=n,n0=n0,original=build(n0,sig),combined=build(n,sig),inflation=float(infl)))
    if not data:raise RuntimeError('No evaluable candidate frames')
    print(f'Profiling {len(data)} frames; fit common detector correction...',flush=True)
    # Train calibration on original observations only; 3 folds held out by frame.
    global_d,ok=fit_global([r['original'] for r in data],width);folds={};foldrows=[]
    for k in range(3):
        tr=[r for j,r in enumerate(data) if j%3!=k];te=[r for j,r in enumerate(data) if j%3==k];d,good=fit_global([r['original'] for r in tr],width);folds[k]=(d,good)
        baseline=sum(min(cost(m,np.zeros(3)) for m in r['original']) for r in te); fitted=sum(min(cost(m,d) for m in r['original']) for r in te);foldrows.append(dict(fold=k+1,train=len(tr),test=len(te),nominal_cost=baseline,corrected_cost=fitted,converged=good,correction=d.tolist()))
    results=[]
    for j,r in enumerate(data):
        d,good=folds[j%3]; pair=r['combined'];p0=r['original'];lo,hi=bound_delta(pair,width);lo0,hi0=bound_delta(p0,width);dc=cost(pair[1],d)-cost(pair[0],d);d0=cost(pair[1],np.zeros(3))-cost(pair[0],np.zeros(3));orig=cost(p0[1],d)-cost(p0[0],d)
        checks=[nonlinear_check(m,d,settings['kv'],settings['precession'],settings['z_margin'],settings['tol_px']) for m in pair];dn=checks[1]['cost']-checks[0]['cost'];sign=1 if lo>a.min_delta else -1 if hi< -a.min_delta else 0
        reason='calibration stress interval includes insufficient evidence';status='unresolved'
        if sign:
            if len(data)<20 or not good or not ok:reason='insufficient shared-calibration training or optimizer failed'
            elif any(c['rot_deg']>1 or c['center_shift']>2 or c['gate_fraction']<.95 or c['within_tol']<.85 for c in checks):reason='local linear refinement or physical gates failed'
            elif sign*dc<a.min_delta or sign*dn<a.min_delta or abs(dn-dc)>max(1.,.2*abs(dc)):reason='nonlinear check does not confirm linearized preference'
            elif sign*orig<=0:reason='original and combined held-out-calibration preferences disagree'
            else:status='provisional_A' if sign>0 else 'provisional_B';reason='conditional preference robust over linearized calibration box'
        results.append(dict(frame=r['frame'],status=status,reason=reason,original=r['n0'],recovered=r['n']-r['n0'],combined=r['n'],inflation=r['inflation'],nominal_delta=d0,heldout_cal_delta=dc,original_delta=orig,original_lo=lo0,original_hi=hi0,combined_lo=lo,combined_hi=hi,nonlinear_delta=dn,rms_A=checks[0]['rms'],rms_B=checks[1]['rms'],rotation_A_deg=checks[0]['rot_deg'],rotation_B_deg=checks[1]['rot_deg'],gate_A=checks[0]['gate_fraction'],gate_B=checks[1]['gate_fraction'],fold=j%3+1))
    syn=synthetic(B,cal); counts=Counter(r['status'] for r in results);counts['not_evaluable']=len(skipped);summary=dict(total_dataset_frames=len(frames),candidate_frames=len(nodes),evaluated=len(data),status_counts=dict(counts),outside_candidate_set=len(frames)-len(nodes),calibration_bound=a.cal_bound,threshold=a.min_delta,global_correction=global_d.tolist(),optimizer_converged=ok,folds=foldrows,warning='Conditional paired HKLs, linearized rotation/center and bounded common detector correction. A/B labels local. No intensity correlations or atomic model. Calibration box is assumed, not measured; cross-frame folds share upstream orientation selection. Bounds apply only to linearized model. Provisional labels are not validated HKLs. No final structure solution.')
    table(out/'frame_global_ambiguity.csv',results);table(out/'synthetic_stress.csv',syn);dump(out/'global_ambiguity_summary.json',summary);dump(out/'global_ambiguity_dashboard.json',dict(summary=summary,frames=results,skipped=skipped,synthetic=syn));dump(out/'manifest.json',dict(version='1.0',inputs=hashes,step11_manifest=sha(base/'step11/manifest.json'),settings=vars(a)));print(json.dumps(summary,indent=2))
    if not a.no_sound:sound('warning' if counts['unresolved'] or skipped else 'success')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise

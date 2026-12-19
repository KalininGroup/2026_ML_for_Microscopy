"""Step 08: conditional geometric ambiguity evidence. Metric only.
Uses Step 07 fixed HKL correspondences; does not establish absolute indexing.
"""
import argparse, csv, io, json, hashlib, os, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
T=np.array([[0,0,1],[0,-1,0],[1,0,0]])

def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def atomic(p,s):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(s,encoding='utf-8');os.replace(t,p)
def dump(p,x):atomic(p,json.dumps(x,indent=2,allow_nan=False))
def table(p,rr,fields):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=fields);w.writeheader();w.writerows(rr);atomic(p,b.getvalue())
def sound(kind):
    try:
        import winsound
        for f in {'success':[1000,1500],'warning':[750],'error':[350,350,350]}[kind]:winsound.Beep(f,220)
    except (ImportError,OSError,RuntimeError):pass

def polar(B):
    u,_,v=np.linalg.svd(B@T@np.linalg.inv(B));return u@v

def fit(q,G,R,c,D,cal,sig):
    # Same observations, same positional objective and parameters for both branches.
    def pred(x):
        U=Rotation.from_rotvec(x[:3]).as_matrix()@R
        p=G@U.T
        return p[:,:2]@D.T/cal+x[3:],p,U
    def fun(x):return ((pred(x)[0]-q)/sig[:,None]).ravel()
    x=least_squares(fun,np.r_[np.zeros(3),c],bounds=(np.r_[[-.08]*3,c-4],np.r_[[.08]*3,c+4]),max_nfev=70,xtol=1e-11,ftol=1e-11,gtol=1e-11)
    p,g,U=pred(x.x)
    return p,g,U,x.x[3:],bool(x.success and not np.any(x.active_mask))

def nuisance(g,D,cal,affine=False):
    # Derivatives of projected spot positions w.r.t. common rotation and center.
    n=len(g);J=np.zeros((n,2,5+(3 if affine else 0)))
    for i,e in enumerate(np.eye(3)):J[:,:,i]=np.cross(e,g)[:,:2]@D.T/cal
    J[:,:,3:5]=np.eye(2)
    if affine:
        p=g[:,:2]@D.T/cal
        for i,m in enumerate([np.eye(2),np.diag([1,-1]),np.array([[0,1],[1,0]])]):J[:,:,5+i]=p@m.T
    return J.reshape(n*2,-1)
def project(v,J):
    u,s,_=np.linalg.svd(J,full_matrices=False);u=u[:,s>max(s[0]*1e-9,1e-12)] if len(s) else u[:,:0]
    return v-u@(u.T@v),u.shape[1]

def evidence(q,h,B,R1,R2,c1,c2,D,cal,sig,stress=True):
    G=h@B.T;G2=(h@T.T)@B.T
    p1,g1,U1,o1,ok1=fit(q,G,R1,c1,D,cal,sig)
    p2,g2,U2,o2,ok2=fit(q,G2,R2,c2,D,cal,sig)
    w=np.repeat(1/sig,2);raw=(p1-p2).ravel()*w;mid=(q-(p1+p2)/2).ravel()*w
    # Tangent space averaged across the two fitted branches. Remove translations and rotations.
    J=(nuisance(g1,D,cal)+nuisance(g2,D,cal))/2*w[:,None]
    d,rank=project(raw,J);m,_=project(mid,J)
    dof=max(1,2*len(q)-rank)
    chi1=float(np.sum(((q-p1)/sig[:,None])**2));chi2=float(np.sum(((q-p2)/sig[:,None])**2))
    inflation=max(1.,np.sqrt(min(chi1,chi2)/dof))
    # Heuristic residual inflation; NOT a calibrated uncertainty or probability.
    d/=inflation;m/=inflation
    strength=float(np.linalg.norm(d));z=float(np.dot(m,d)/strength) if strength>1e-7 else 0.
    JA=(nuisance(g1,D,cal,True)+nuisance(g2,D,cal,True))/2*w[:,None]
    ds,_=project(raw/inflation,JA);ms,_=project(mid/inflation,JA);ss=float(np.linalg.norm(ds));zs=float(np.dot(ms,ds)/ss) if ss>1e-7 else 0.
    contribution=(2*m*d).reshape(-1,2).sum(axis=1)
    return dict(p1=p1,p2=p2,g1=g1,g2=g2,o1=o1,o2=o2,fit_ok=ok1 and ok2,strength=strength,z=z,stress_strength=ss,stress_z=zs,inflation=float(inflation),chi_A=chi1,chi_B=chi2,delta_chi=chi2-chi1,rank=rank,contribution=contribution,signature=(d.reshape(-1,2)*sig[:,None]*inflation))

def friedel(q,h,sig):
    idx={tuple(v):i for i,v in enumerate(h)};pairs=[]
    for i,v in enumerate(h):
        j=idx.get(tuple(-v))
        if j is not None and j>i:pairs.append((i,j))
    if not pairs:return pairs,None,None
    i,j=np.array(pairs).T;mid=(q[i]+q[j])/2;wt=4/(sig[i]**2+sig[j]**2);center=np.average(mid,axis=0,weights=wt)
    # Pair scatter diagnoses breakdown of planar inversion; no independent evidence added.
    scatter=float(np.sqrt(np.average(np.sum((mid-center)**2,axis=1),weights=wt)))
    return pairs,center,scatter

def gate(g,kv,precession,zmargin):
    lam=12.2639/np.sqrt(kv*1000*(1+kv*1000/1021997.9));r=np.linalg.norm(g[:,:2],axis=1)
    return np.abs(g[:,2]+.5*lam*r*r)<=np.sin(np.deg2rad(precession))*r+zmargin

def synthetic(B,direct,cal,trials):
    # Known HKLs and correct seed family, no image formation/detection. Idealized test.
    rng=np.random.default_rng(823);H=np.array([[h,0,l] for h in range(-6,7) for l in range(-6,7) if h or l]);H=H[rng.choice(len(H),30,replace=False)]
    # View along b; small off-zone tilt. Both hypotheses get equal fitting freedom.
    R=Rotation.from_euler('x',88,degrees=True).as_matrix();D=np.eye(2);out=[]
    for label,B0 in [('equal_a_c',np.linalg.inv(np.column_stack((direct[:,0],direct[:,1],direct[:,2]*np.linalg.norm(direct[:,0])/np.linalg.norm(direct[:,2])))).T),('aspirin_metric',B)]:
        Q=polar(B0)
        for noise in [.05,.1,.25,.5,1.]:
            for distortion in [0.,.003]:
                decisions=Counter();strength=[];zs=[]
                for t in range(trials):
                    truth=t%2;G=(H if truth==0 else H@T.T)@B0.T;Rt=R if truth==0 else R@Q.T
                    q=(G@Rt.T)[:,:2]/cal@np.diag([1+distortion,1-distortion])+np.array([.4,-.2])+rng.normal(0,noise,(len(H),2))
                    e=evidence(q,H,B0,R,R@Q.T,np.zeros(2),np.zeros(2),D,cal,np.full(len(H),noise));strength.append(e['strength']);zs.append(e['z']);z=e['z']
                    # Conditional position-only rule, no PED gate or empirical quality flags in this toy model.
                    if e['strength']<4 or abs(z)<2.5 or not e['fit_ok']:decisions['undecided']+=1
                    elif (z>0)==(truth==0):decisions['correct']+=1
                    else:decisions['wrong']+=1
                out.append(dict(cell=label,noise_px=noise,unmodeled_ellipticity=distortion,trials=trials,correct=decisions['correct'],wrong=decisions['wrong'],undecided=decisions['undecided'],median_strength=float(np.median(strength)),median_abs_z=float(np.median(np.abs(zs)))))
    return out

FF='frame status reason step07_status n_spots friedel_pairs friedel_center_x_px friedel_center_y_px friedel_center_scatter_px fitted_center_A_x_px fitted_center_A_y_px rms_A_px rms_B_px raw_delta_chi2 effective_separation_sigma signed_evidence_z stress_separation_sigma stress_z residual_inflation gate_A_fraction gate_B_fraction'.split()
SF='frame spot_id h k l x_px y_px pred_A_x_px pred_A_y_px pred_B_x_px pred_B_y_px fingerprint_dx_px fingerprint_dy_px contribution sigma_px friedel_partner'.split()

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',default='results');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--allow-partial',action='store_true');ap.add_argument('--sigma-floor',type=float,default=.35);ap.add_argument('--synthetic-trials',type=int,default=20);ap.add_argument('--no-sound',action='store_true');a=ap.parse_args()
    if a.limit<0 or a.sigma_floor<=0 or a.synthetic_trials<2:ap.error('Invalid settings')
    b=Path(a.results);out=b/'step08';out.mkdir(exist_ok=True)
    meta=json.loads((b/'step02/reciprocal_summary.json').read_text());B=np.asarray(meta['reciprocal_basis_columns_A^-1']);direct=np.asarray(meta['direct_basis_columns_A']);cal=float(meta['calibration_A^-1_per_px']);prior=json.loads((b/'step07/manifest.json').read_text())['settings'];D=np.asarray(prior['detector_matrix']);frames=read(b/'frames.csv');base={r['frame']:r for r in read(b/'step07/frame_orientation.csv')};sp=defaultdict(list)
    for s in read(b/'step07/orientation_spots.csv'):sp[s['frame']].append(s)
    if len(base)!=len(frames) and not a.allow_partial:raise RuntimeError('Complete Step 07 first (or use --allow-partial for a separate pilot).')
    target=[f for f in frames if f['frame'] in base];target=target[:a.limit] if a.limit else target
    if not target:raise RuntimeError('No Step 07 results')
    rr=[];ss=[]
    def publish():
        table(out/'frame_ambiguity.csv',rr,FF);table(out/'ambiguity_spots.csv',ss,SF)
        s=dict(frames_processed=len(rr),frames_total=len(frames),status_counts=dict(Counter(x['status'] for x in rr)),evaluated=sum('signed_evidence_z' in x for x in rr),friedel_pairs_total=sum(x.get('friedel_pairs',0) for x in rr),sigma_floor_px=a.sigma_floor,warning='Conditional matched-HKL evidence only. A/B local. No validated resolution or probabilities. Residual inflation and gates heuristic. Full affine stress is diagnostic, not detector calibration. Friedel pairs use the same observations, not independent evidence.');dump(out/'ambiguity_summary.json',s);return s
    for j,f in enumerate(target):
        name=f['frame'];r=base[name];spots=sp[name];n=len(spots);v=dict(frame=name,step07_status=r['status'],n_spots=n,status='not_evaluated',reason='insufficient matched spots or seed',friedel_pairs=0)
        if n>=6 and r['orientation_A_crystal_to_lab'] and r['orientation_B_crystal_to_lab']:
            h=np.array([[int(s[k+'_A']) for k in 'hkl'] for s in spots]);h2=np.array([[int(s[k+'_B']) for k in 'hkl'] for s in spots]);assert np.array_equal(h2,h@T.T),'Unexpected alternative indexing transform'
            # Convert image coordinates to lab xy (positive y up), relative to Step 01 center.
            origin=np.array([float(f['center_x_px']),float(f['center_y_px'])]);flip=np.array([1,-1]);q=(np.array([[float(s['x_refined_px']),float(s['y_refined_px'])] for s in spots])-origin)*flip;sig=np.hypot([float(s['sigma_position_px']) for s in spots],a.sigma_floor)
            R1=np.array(json.loads(r['orientation_A_crystal_to_lab']));R2=np.array(json.loads(r['orientation_B_crystal_to_lab']));c1=np.array([float(r['center_dx_A_px']),-float(r['center_dy_A_image_px'])]);c2=np.array([float(r['center_dx_B_px']),-float(r['center_dy_B_image_px'])]);pairs,center,scatter=friedel(q,h,sig)
            # Use pair midpoint as shared center seed only when consistent with previous center.
            if len(pairs)>=2 and scatter<1.5 and max(np.linalg.norm(center-c1),np.linalg.norm(center-c2))<2:c1=c2=center
            e=evidence(q,h,B,R1,R2,c1,c2,D,cal,sig);ga=gate(e['g1'],prior['kv'],prior['precession'],prior['z_margin']);gb=gate(e['g2'],prior['kv'],prior['precession'],prior['z_margin']);z=e['z'];strength=e['strength'];stress=e['stress_strength'];sz=e['stress_z'];status='unresolved';reason='insufficient conditional evidence'
            if r['status']!='candidate_indexed':reason='Step 07 low confidence'
            elif not e['fit_ok']:reason='fit did not converge inside bounds'
            elif not (ga.all() and gb.all()):reason='one or both branches fail the approximate excitation gate'
            elif strength<4 or abs(z)<2.5:reason='weak separation or observed evidence'
            elif stress<2 or abs(sz)<1 or np.sign(sz)!=np.sign(z):reason='sensitive to free affine detector stress test'
            elif np.sign(e['delta_chi'])!=np.sign(z):reason='directional and residual evidence disagree'
            else:status='provisional_A' if z>0 else 'provisional_B';reason='conditional geometry preference; not validated HKL'
            v.update(status=status,reason=reason,friedel_pairs=len(pairs),friedel_center_x_px=float(center[0]+origin[0]) if center is not None else None,friedel_center_y_px=float(origin[1]-center[1]) if center is not None else None,friedel_center_scatter_px=scatter,fitted_center_A_x_px=float(e['o1'][0]+origin[0]),fitted_center_A_y_px=float(origin[1]-e['o1'][1]),rms_A_px=float(np.sqrt(np.mean(np.sum((q-e['p1'])**2,axis=1)))),rms_B_px=float(np.sqrt(np.mean(np.sum((q-e['p2'])**2,axis=1)))),raw_delta_chi2=e['delta_chi'],effective_separation_sigma=strength,signed_evidence_z=z,stress_separation_sigma=stress,stress_z=sz,residual_inflation=e['inflation'],gate_A_fraction=float(ga.mean()),gate_B_fraction=float(gb.mean()))
            partners={i:j for i,j in pairs};partners.update({j:i for i,j in pairs})
            for i,s in enumerate(spots):
                p1=e['p1'][i]*flip+origin;p2=e['p2'][i]*flip+origin;d=e['signature'][i]*flip;xy=q[i]*flip+origin
                ss.append(dict(frame=name,spot_id=s['spot_id'],h=int(h[i,0]),k=int(h[i,1]),l=int(h[i,2]),x_px=float(xy[0]),y_px=float(xy[1]),pred_A_x_px=float(p1[0]),pred_A_y_px=float(p1[1]),pred_B_x_px=float(p2[0]),pred_B_y_px=float(p2[1]),fingerprint_dx_px=float(d[0]),fingerprint_dy_px=float(d[1]),contribution=float(e['contribution'][i]),sigma_px=float(sig[i]),friedel_partner=spots[partners[i]]['spot_id'] if i in partners else ''))
        rr.append(v);print(f'{j+1}/{len(target)} | {v["status"]} | {v["reason"]}',flush=True)
        if (j+1)%10==0:publish()
    s=publish();syn=synthetic(B,direct,cal,a.synthetic_trials);table(out/'synthetic_validation.csv',syn,list(syn[0]));s['synthetic_trials_total']=sum(x['trials'] for x in syn);dump(out/'ambiguity_summary.json',s)
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');ev=[r for r in rr if 'signed_evidence_z' in r];ax[0].scatter([r['effective_separation_sigma'] for r in ev],[r['signed_evidence_z'] for r in ev]);ax[0].axhline(2.5,ls='--',color='gray');ax[0].axhline(-2.5,ls='--',color='gray');ax[0].axvline(4,ls='--',color='gray');ax[0].set(xlabel='Conditional separation (sigma units)',ylabel='Signed evidence (nominal z)',title='Experimental: fixed HKL hypotheses');
    for dist in [0.,.003]:
        v=[x for x in syn if x['cell']=='aspirin_metric' and x['unmodeled_ellipticity']==dist];ax[1].plot([x['noise_px'] for x in v],[100*x['correct']/x['trials'] for x in v],marker='o',label=f'Correct, distortion {dist*100:.1f}%');ax[1].plot([x['noise_px'] for x in v],[100*x['wrong']/x['trials'] for x in v],marker='x',ls='--',label=f'Wrong, distortion {dist*100:.1f}%')
    ax[1].set(xlabel='Simulated noise (px / coordinate)',ylabel='% of trials',ylim=(-3,103),title='Idealized known-HKL simulation');ax[1].legend(fontsize=8);fig.savefig(out/'ambiguity_preview.png',dpi=150);plt.close(fig);print(json.dumps(s,indent=2));
    if not a.no_sound:sound('warning' if any(x['status'] in ('unresolved','not_evaluated') for x in rr) else 'success')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise

"""Conditional fixed-orientation validation of Step 09 weak reflections.
Metric only: no atoms, space group, strain, intensity correlations, or branch selection.
Outputs are diagnostics, not final HKLs or calibrated probabilities.
"""
import argparse,csv,io,json,os,sys,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
T=np.array([[0,0,1],[0,-1,0],[1,0,0]])

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def atomic(p,text):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(text,encoding='utf-8');os.replace(t,p)
def table(p,rs,fields):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=fields);w.writeheader();w.writerows(rs);atomic(p,b.getvalue())
def dump(p,v):atomic(p,json.dumps(v,indent=2,allow_nan=False))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sound(kind):
    try:
        import winsound
        for f in {'success':[1000,1500],'warning':[750],'error':[350,350,350]}[kind]:winsound.Beep(f,220)
    except (ImportError,OSError,RuntimeError):pass

def hkl(s,branch):return np.array([int(s[k+'_'+branch]) for k in 'hkl'])
def xy(s,prefix=''):return np.array([float(s[prefix+'x_refined_px']),float(s[prefix+'y_refined_px'])])
def project(h,B,R,D,cal,c,kv,pre,z):
    g=h@B.T@R.T;r=np.linalg.norm(g[:2]);lam=12.2639/np.sqrt(kv*1000*(1+kv*1000/1021997.9));gate=abs(g[2]+.5*lam*r*r)<=np.sin(np.deg2rad(pre))*r+z
    return (g[:2]@D.T/cal)*[1,-1]+c,bool(gate)
def metrics(q,p1,p2,sigma):
    a=float(np.linalg.norm(q-p1));b=float(np.linalg.norm(q-p2));sep=float(np.linalg.norm(p1-p2));return a,b,sep,(b*b-a*a)/(sigma*sigma),(sep/sigma)**2
SF='frame h_A k_A l_A h_B k_B l_B x_refined_px y_refined_px pred_A_x_px pred_A_y_px pred_B_x_px pred_B_y_px sigma_local_px sigma_effective_px residual_A_px residual_B_px separation_px gate_A gate_B compatible_A compatible_B status reason delta_chi2_fixed separation_squared_sigma score snr intensity_model_counts'.split()
FF='frame status recovered consistent rejected compatible_both compatible_A_only compatible_B_only n_original original_rms_A_px original_rms_B_px new_rms_A_px new_rms_B_px combined_rms_A_px combined_rms_B_px original_delta_chi2_fixed recovered_delta_chi2_fixed combined_delta_chi2_fixed original_separation_squared_sigma recovered_separation_squared_sigma combined_separation_squared_sigma residual_scale_px'.split()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',default='results');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--allow-partial',action='store_true');ap.add_argument('--tol-px',type=float,default=1.75);ap.add_argument('--sigma-floor',type=float,default=.35);ap.add_argument('--max-z',type=float,default=3.);ap.add_argument('--duplicate-px',type=float,default=3.);ap.add_argument('--no-sound',action='store_true');a=ap.parse_args()
    if a.limit<0 or min(a.tol_px,a.sigma_floor,a.max_z,a.duplicate_px)<=0:ap.error('Invalid settings')
    b=Path(a.results);out=b/'step09b';out.mkdir(parents=True,exist_ok=True)
    paths={k:b/v for k,v in {'frames':'frames.csv','meta':'step02/reciprocal_summary.json','prior':'step07/manifest.json','ori':'step07/frame_orientation.csv','old':'step07/orientation_spots.csv','weak':'step09/weak_reflections.csv','recovery':'step09/frame_recovery.csv','weak_summary':'step09/recovery_summary.json'}.items()}
    frames=read(paths['frames']);ori={r['frame']:r for r in read(paths['ori'])};rec={r['frame']:r for r in read(paths['recovery'])};summary=json.loads(paths['weak_summary'].read_text());old=defaultdict(list);weak=defaultdict(list)
    for r in read(paths['old']):old[r['frame']].append(r)
    for r in read(paths['weak']):
        if r['status']=='recovered_candidate':weak[r['frame']].append(r)
    if not a.allow_partial and (len(rec)!=len(frames) or len(ori)!=len(frames)):raise RuntimeError('Complete Step 07 and 09 first. --allow-partial is only for a pilot.')
    if sum(map(len,weak.values()))!=summary['recovered_candidates'] or any(len(weak[k])!=int(r['candidates_recovered']) for k,r in rec.items()):raise RuntimeError('Step 09 tables disagree; wait until processing is finished.')
    meta=json.loads(paths['meta'].read_text());B=np.array(meta['reciprocal_basis_columns_A^-1']);cal=float(meta['calibration_A^-1_per_px']);prior=json.loads(paths['prior'].read_text())['settings'];D=np.array(prior['detector_matrix']);kv=prior['kv'];pre=prior['precession'];zm=prior['z_margin']
    target=[f for f in frames if f['frame'] in rec and f['frame'] in ori];target=target[:a.limit] if a.limit else target
    if not target:raise RuntimeError('No frames to validate')
    rr=[];ss=[];dump(out/'manifest.json',dict(version='1.0',inputs={k:sha(p) for k,p in paths.items()},settings=vars(a)))
    def publish():
        table(out/'frame_validation.csv',rr,FF);table(out/'reflection_validation.csv',ss,SF)
        n=sum(r['recovered'] for r in rr);ok=sum(r['consistent'] for r in rr);ev=[r for r in rr if r['consistent']>0];s=dict(frames_processed=len(rr),frames_total=len(frames),recovered_examined=n,conditionally_consistent=ok,rejected=n-ok,compatible_both=sum(r['compatible_both'] for r in rr),compatible_A_only=sum(r['compatible_A_only'] for r in rr),compatible_B_only=sum(r['compatible_B_only'] for r in rr),patterns_with_consistent_spots=len(ev),median_recovered_rms_A_px=float(np.median([r['new_rms_A_px'] for r in ev])) if ev else None,median_recovered_rms_B_px=float(np.median([r['new_rms_B_px'] for r in ev])) if ev else None,median_added_fixed_separation_squared_sigma=float(np.median([r['recovered_separation_squared_sigma'] for r in ev])) if ev else None,rejection_reasons=dict(Counter(r['reason'] for r in ss if r['status']=='rejected')),warning='Conditional geometry only; guided search and shared selection bias. Fixed A/B are local labels; no global branch decision. Separation squared is an optimistic fixed-model diagnostic, not independent evidence or a probability. No final HKLs or quantitative intensities. Detector/strain fixed.');dump(out/'validation_summary.json',s);return s
    for i,f in enumerate(target,1):
        name=f['frame'];r=ori[name];spots=weak[name];v=dict(frame=name,status='not_searched' if rec[name]['status']!='searched' else 'no_recovered',recovered=len(spots),consistent=0,rejected=0,compatible_both=0,compatible_A_only=0,compatible_B_only=0,n_original=len(old[name]))
        if spots:
            if r['status']!='candidate_indexed':raise RuntimeError('Unexpected seed status: '+name)
            origin=np.array([float(f['center_x_px']),float(f['center_y_px'])]);R=[np.array(json.loads(r[f'orientation_{s}_crystal_to_lab'])) for s in 'AB'];C=[origin+[float(r[f'center_dx_{s}_px']),float(r[f'center_dy_{s}_image_px'])] for s in 'AB']
            def calc(s):
                h=hkl(s,'A');h2=hkl(s,'B');assert np.array_equal(h2,T@h),'Invalid A/B HKL transform';p1,g1=project(h,B,R[0],D,cal,C[0],kv,pre,zm);p2,g2=project(h2,B,R[1],D,cal,C[1],kv,pre,zm);q=xy(s);loc=float(s['sigma_position_px']);
                if not np.isfinite(np.r_[p1,p2,q,loc]).all() or loc<=0:raise ValueError('Invalid spot position or uncertainty')
                for p,branch in [(p1,'A'),(p2,'B')]:
                    expected=np.array([float(s[f'pred_{branch}_x_px']),float(s[f'pred_{branch}_y_px'])]);
                    if np.linalg.norm(p-expected)>1e-4:raise RuntimeError('Stored prediction differs from Step 07 geometry; rerun earlier steps.')
                return h,h2,p1,p2,g1,g2,q,loc
            base=[calc(s) for s in old[name]]
            if not base:raise RuntimeError('Missing original matched spots')
            ba=np.array([np.linalg.norm(x[6]-x[2]) for x in base]);bb=np.array([np.linalg.norm(x[6]-x[3]) for x in base]);scale=float(np.sqrt(min(np.mean(ba**2),np.mean(bb**2))/2));floor=max(a.sigma_floor,scale);v['residual_scale_px']=scale
            def m(x):return metrics(x[6],x[2],x[3],np.hypot(x[7],floor))
            bas=np.array([m(x) for x in base]);accepted=[];seen={tuple(x[0]) for x in base};seenB={tuple(x[1]) for x in base};positions=[x[6] for x in base]
            # Deterministic duplicate handling: stronger independent image score first.
            for s in sorted(spots,key=lambda x:float(x['score']),reverse=True):
                h,h2,p1,p2,g1,g2,q,loc=x=calc(s);sig=float(np.hypot(loc,floor));ea,eb,sep,delta,info=m(x);ca=bool(g1 and ea<=a.tol_px and ea/sig<=a.max_z);cb=bool(g2 and eb<=a.tol_px and eb/sig<=a.max_z);reason='compatible'
                if tuple(h) in seen or tuple(h2) in seenB or (positions and min(np.linalg.norm(q-p) for p in positions)<a.duplicate_px):reason='duplicate'
                elif not (ca or cb):reason='outside_geometry_or_gate'
                ok=reason=='compatible';v['consistent' if ok else 'rejected']+=1
                if ok:
                    v['compatible_both' if ca and cb else 'compatible_A_only' if ca else 'compatible_B_only']+=1;seen.add(tuple(h));seenB.add(tuple(h2));positions.append(q);accepted.append([ea,eb,sep,delta,info])
                row={k:s[k] for k in ('frame','h_A','k_A','l_A','h_B','k_B','l_B','score','snr','intensity_model_counts')};row.update(x_refined_px=float(q[0]),y_refined_px=float(q[1]),pred_A_x_px=float(p1[0]),pred_A_y_px=float(p1[1]),pred_B_x_px=float(p2[0]),pred_B_y_px=float(p2[1]),sigma_local_px=loc,sigma_effective_px=sig,residual_A_px=ea,residual_B_px=eb,separation_px=sep,gate_A=int(g1),gate_B=int(g2),compatible_A=int(ca),compatible_B=int(cb),status='conditionally_consistent' if ok else 'rejected',reason=reason,delta_chi2_fixed=delta,separation_squared_sigma=info);ss.append(row)
            v['status']='evaluated';v.update(original_rms_A_px=float(np.sqrt(np.mean(bas[:,0]**2))),original_rms_B_px=float(np.sqrt(np.mean(bas[:,1]**2))),original_delta_chi2_fixed=float(bas[:,3].sum()),original_separation_squared_sigma=float(bas[:,4].sum()),recovered_delta_chi2_fixed=0.,recovered_separation_squared_sigma=0.)
            comb=bas
            if accepted:
                x=np.array(accepted);comb=np.vstack([bas,x]);v.update(new_rms_A_px=float(np.sqrt(np.mean(x[:,0]**2))),new_rms_B_px=float(np.sqrt(np.mean(x[:,1]**2))),recovered_delta_chi2_fixed=float(x[:,3].sum()),recovered_separation_squared_sigma=float(x[:,4].sum()))
            v.update(combined_rms_A_px=float(np.sqrt(np.mean(comb[:,0]**2))),combined_rms_B_px=float(np.sqrt(np.mean(comb[:,1]**2))),combined_delta_chi2_fixed=float(comb[:,3].sum()),combined_separation_squared_sigma=float(comb[:,4].sum()))
        rr.append(v);print(f'{i}/{len(target)} | {v["status"]} | compatible {v["consistent"]}/{v["recovered"]}',flush=True)
        if i%20==0:publish()
    s=publish();print(json.dumps(s,indent=2));
    if not a.no_sound:sound('warning' if s['rejected'] or not s['conditionally_consistent'] else 'success')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise

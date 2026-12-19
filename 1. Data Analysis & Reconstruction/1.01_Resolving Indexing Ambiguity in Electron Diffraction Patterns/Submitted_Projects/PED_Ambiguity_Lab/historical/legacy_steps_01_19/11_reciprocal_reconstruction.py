"""Conditional 3D reconstruction from measured detector coordinates, no branch selection."""
import argparse,csv,json,hashlib,os,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np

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
def sound(ok):
    try:
        import winsound
        for f in ([1000,1500] if ok else [350]*3):winsound.Beep(f,220)
    except (ImportError,OSError,RuntimeError):pass
def hkl(r,b):return tuple(int(r[k+'_'+b]) for k in 'hkl')
def solve(group,ideal,maxcond):
    # fit a common 3D displacement around the ideal using only measured transverse residuals
    X=np.concatenate([g[1]/g[3] for g in group]);y=np.concatenate([g[2]/g[3] for g in group]);u,s,v=np.linalg.svd(X,full_matrices=False)
    rank=int(np.sum(s>s[0]*1e-8));cond=float(s[0]/s[-1]) if rank==3 else None
    out=dict(n=len(group),rank=rank,condition=cond,xyz=None,delta=None,rms_px=None)
    if rank==3 and cond<=maxcond:
        d=np.linalg.lstsq(X,y,rcond=None)[0];res=np.concatenate([g[1]@d-g[2] for g in group]);out.update(xyz=(ideal+d).tolist(),delta=float(np.linalg.norm(d)),rms_px=float(np.sqrt(np.sum(res**2)/len(group))))
    return out

def verify_step07_inputs(manifest, hashes):
    # Step 07 stored OS-native relative path strings in its manifest.
    # Normalize only the keys, never skip or relax the SHA-256 checks.
    normalized = {}
    for name, digest in manifest['inputs'].items():
        key = name.replace('\\', '/')
        if key in normalized and normalized[key] != digest:
            raise RuntimeError('Conflicting Step 07 input hashes: ' + key)
        normalized[key] = digest
    for k, name in [('frames', 'frames.csv'), ('meta', 'step02/reciprocal_summary.json')]:
        if name not in normalized:
            raise RuntimeError('Step 07 manifest missing input: ' + name)
        if normalized[name] != hashes[k]:
            raise RuntimeError('Step 07 input changed: ' + name)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results');p.add_argument('--allow-partial',action='store_true');p.add_argument('--max-condition',type=float,default=30);p.add_argument('--sigma-floor',type=float,default=.35);p.add_argument('--no-sound',action='store_true');a=p.parse_args()
    if a.max_condition<1 or a.sigma_floor<=0:p.error('Invalid settings')
    base=Path(a.results);out=base/'step11';out.mkdir(exist_ok=True)
    paths={k:base/v for k,v in dict(frames='frames.csv',ori='step07/frame_orientation.csv',old='step07/orientation_spots.csv',val='step09b/reflection_validation.csv',vf='step09b/frame_validation.csv',vm='step09b/manifest.json',meta='step02/reciprocal_summary.json',om='step07/manifest.json',nodes='step10/frame_connectivity.csv',cm='step10/manifest.json').items()}
    hashes={k:sha(v) for k,v in paths.items()};cm=json.loads(paths['cm'].read_text());om=json.loads(paths['om'].read_text())
    for k,h in cm['inputs'].items():
        if k in hashes and hashes[k]!=h:raise RuntimeError('Step 10 input changed: '+k+'; rerun Step 10')
    verify_step07_inputs(om, hashes)
    if not a.allow_partial and (cm['settings'].get('allow_partial') or cm['settings'].get('limit')):raise RuntimeError('Run complete Step 10 first (or use --allow-partial for pilot)')
    frames={r['frame']:r for r in read(paths['frames'])};ori={r['frame']:r for r in read(paths['ori'])};nodes=read(paths['nodes']);meta=json.loads(paths['meta'].read_text());B=np.array(meta['reciprocal_basis_columns_A^-1']);D=np.array(om['settings']['detector_matrix']);cal=float(meta['calibration_A^-1_per_px']);old=defaultdict(list);new=defaultdict(list)
    for r in read(paths['old']):old[r['frame']].append(r)
    for r in read(paths['val']):new[r['frame']].append(r)
    points={'A':[],'B':[]};groups={b:defaultdict(list) for b in points};obs=[]
    for node in nodes:
        f=node['frame'];i=int(node['i']);seen=set();counts=Counter();frame=frames[f];o=ori[f]
        models={}
        for b in points:
            R=np.array(json.loads(o[f'orientation_{b}_crystal_to_lab']));c=np.array([float(frame['center_x_px'])+float(o[f'center_dx_{b}_px']),float(frame['center_y_px'])+float(o[f'center_dy_{b}_image_px'])]);P=D@R[:2,:]/cal;models[b]=(R,c,P)
        for source,rows in [('original',old[f]),('recovered',new[f])]:
            for r in rows:
                if source=='original' and int(r['B_passes_gate'])!=1:continue
                if source=='recovered' and (r['status']!='conditionally_consistent' or not(int(r['compatible_A']) and int(r['compatible_B']))):continue
                h=hkl(r,'A')
                if h in seen:continue
                if hkl(r,'B')!=(h[2],-h[1],h[0]) or h==(0,0,0):raise RuntimeError('Invalid ambiguity transform')
                seen.add(h);counts[source]+=1
                xy=np.array([float(r['x_refined_px']),float(r['y_refined_px'])]);sigma=float(r['sigma_position_px'] if source=='original' else r['sigma_local_px']);sigma_eff=max(a.sigma_floor,float(np.hypot(sigma,a.sigma_floor)),float(r.get('sigma_effective_px') or 0));inten=float(r['intensity_model_counts'])
                for b,(R,c,P) in models.items():
                    h=hkl(r,b);ideal=B@h;q=(xy-c)*[1,-1];e=q-P@ideal;pred=np.array([float(r[f'pred_{b}_x_px']),float(r[f'pred_{b}_y_px'])]);check=np.linalg.norm(pred-(c+(P@ideal)*[1,-1]))
                    if check>1e-5:raise RuntimeError(f'Projection mismatch {f} {b}: {check}')
                    delta=R[:2,:].T@np.linalg.solve(D,e*cal);lift=ideal+delta;item=dict(frame=i,source=source,hkl=list(h),ideal=ideal.tolist(),lifted=lift.tolist(),residual_px=float(np.linalg.norm(e)),sigma_local_px=sigma,intensity_proxy=inten)
                    points[b].append(item);groups[b][h].append((source,P,e,sigma_eff));obs.append(dict(branch=b,frame=i,source=source,h=h[0],k=h[1],l=h[2],gx_ideal=ideal[0],gy_ideal=ideal[1],gz_ideal=ideal[2],gx_lifted=lift[0],gy_lifted=lift[1],gz_lifted=lift[2],residual_px=item['residual_px'],sigma_local_px=sigma,intensity_proxy=inten))
        if counts['original']!=int(node['original']) or counts['recovered']!=int(node['recovered']):raise RuntimeError('Step 10 count mismatch: '+f)
    pooled={b:[] for b in points};poolcsv=[];stats={}
    for b in points:
        for h,group in sorted(groups[b].items()):
            ideal=B@h;allfit=solve(group,ideal,a.max_condition);og=[g for g in group if g[0]=='original'];oldfit=solve(og,ideal,a.max_condition) if og else dict(n=0,rank=0,condition=None,xyz=None,delta=None,rms_px=None);item=dict(hkl=list(h),ideal=ideal.tolist(),original=oldfit,combined=allfit,recovered=len(group)-len(og));pooled[b].append(item)
            for label,fit in [('original',oldfit),('combined',allfit)]:
                xyz=fit['xyz'] or [None]*3;poolcsv.append(dict(branch=b,subset=label,h=h[0],k=h[1],l=h[2],n=fit['n'],rank=fit['rank'],condition=fit['condition'],gx=xyz[0],gy=xyz[1],gz=xyz[2],delta_Ainv=fit['delta'],rms_px=fit['rms_px']))
        fits=[r['combined'] for r in pooled[b] if r['combined']['xyz'] is not None];stats[b]=dict(observations=len(points[b]),unique_HKL=len(pooled[b]),original_3d=sum(r['original']['xyz'] is not None for r in pooled[b]),combined_3d=len(fits),rank3=sum(r['combined']['rank']==3 for r in pooled[b]),median_pooled_rms_px=float(np.median([x['rms_px'] for x in fits])) if fits else None,median_lifted_residual_px=float(np.median([x['residual_px'] for x in points[b]])) if points[b] else None)
    summary=dict(frames=len(nodes),original_observations=sum(x['source']=='original' for x in points['A']),recovered_observations=sum(x['source']=='recovered' for x in points['A']),max_condition=a.max_condition,branches=stats,warning='Conditional all-local-A or all-local-B labels, not a globally consistent branch decision. Lifted points retain theoretical depth; only two detector coordinates are measured. Pooled full-rank fits assume common HKL and fixed orientations; uncertainties are heuristic and correlated. No atomic model, space group, strain, intensity merging or final HKL validation. Intensity proxy is not quantitative.')
    table(out/'reciprocal_observations.csv',obs);table(out/'pooled_hkl.csv',poolcsv);dump(out/'reconstruction_summary.json',summary);dump(out/'reconstruction_dashboard.json',dict(summary=summary,points=points,pooled=pooled,basis=B.tolist()));dump(out/'manifest.json',dict(version='1.0.1',inputs=hashes,settings=vars(a)));print(json.dumps(summary,indent=2))
    if not a.no_sound:sound(True)
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound(False)
        raise

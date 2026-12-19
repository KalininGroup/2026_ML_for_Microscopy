"""Independent held-out geometric rescue; does not overwrite previous results."""
import argparse, importlib.util, pathlib, json, csv, hashlib, os
from collections import defaultdict, Counter
import numpy as np
P=pathlib.Path

def load_indexer():
    p=P(__file__).with_name('03_geometric_indexing.py')
    spec=importlib.util.spec_from_file_location('indexer',p); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def atomic(p,s):
    t=p.with_suffix('.tmp');t.write_text(s,encoding='utf-8');os.replace(t,p)
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',default='results');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--pairs',type=int,default=45);ap.add_argument('--refine',type=int,default=24);a=ap.parse_args();m=load_indexer();b=P(a.results);o=b/'step16';o.mkdir(exist_ok=True);cp=o/'checkpoints';cp.mkdir(exist_ok=True)
    paths=['frames.csv','step04/refined_spots.csv','step07/frame_orientation.csv','step02/reciprocal_summary.json','step02/reciprocal_lattice.csv','step05/manifest.json']
    sig={'inputs':{p:hashlib.sha256((b/p).read_bytes()).hexdigest() for p in paths},'pairs':a.pairs,'refine':a.refine,'version':1};man=o/'manifest.json'
    if man.exists() and json.loads(man.read_text())!=sig:raise RuntimeError('Inputs/settings changed; archive results/step16 before restarting.')
    atomic(man,json.dumps(sig));prior=json.loads((b/paths[5]).read_text())['settings'];a.kv=prior['kv'];a.precession=prior['precession'];a.z_margin=prior['z_margin'];a.tol_px=prior['tol_px'];a.center_px=prior['center_px'];meta=json.loads((b/paths[3]).read_text());B=np.array(meta['reciprocal_basis_columns_A^-1']);cal=meta['calibration_A^-1_per_px'];lat=np.array([[float(r[k]) for k in ('gx_A^-1','gy_A^-1','gz_A^-1')] for r in read(b/paths[4])]);idx=m.Indexer(B,lat[np.linalg.norm(lat,axis=1)<.8],cal,a)
    frames=read(b/paths[0]);old={r['frame']:r for r in read(b/paths[2])};assert len(old)==len(frames),'Finish Step 07 first';groups=defaultdict(list)
    for r in read(b/paths[1]):
        if r['accepted']=='1':groups[r['frame']].append(r)
    baseline=sum(r['status']=='candidate_indexed' for r in old.values());targets=[f for f in frames if old[f['frame']]['status']!='candidate_indexed'];cache={p.stem:json.loads(p.read_text()) for p in cp.glob('*.json')}
    def publish():
        rr=list(cache.values());s={'baseline_candidates':baseline,'total_frames':len(frames),'targets':len(targets),'processed':len(rr),'rescued_candidates':sum(r['status']=='rescued_candidate' for r in rr),'status_counts':dict(Counter(r['status'] for r in rr)),'frames':rr};atomic(o/'rescue_dashboard.json',json.dumps(s,allow_nan=False));return s
    for j,f in enumerate(targets[:a.limit or None]):
        key=str(j);name=f['frame'];
        if key in cache:continue
        rr=groups[name];n=len(rr);r=dict(frame=name,accepted=n,status='insufficient_spots',train_matches=0,test_matches=0,test_n=0,matched=0)
        if n>=12 and not int(f['center_at_edge']):
            q=(np.array([[float(x['x_refined_px']),float(x['y_refined_px'])] for x in rr])-np.array([float(f['center_x_px']),float(f['center_y_px'])]))*[cal,-cal];response=np.array([float(x['snr']) for x in rr]);order=np.random.default_rng(2026+j).permutation(n);test=order[:max(4,n//3)];train=order[len(test):];r.update(status='no_validated_orientation',test_n=len(test));best,alt,_=idx.index(q[train],response[train]);
            if best is not None and alt is not None:
                R,off,h,p,e,v=best;ht,pt,et,vt=idx.assign(R,off,q[test]);ha,pa,ea,va=idx.assign(R,off,q);span=np.linalg.svd(q[va]-q[va].mean(axis=0),compute_uv=False) if va.sum()>=3 else [0,0];r.update(train_matches=int(v.sum()),test_matches=int(vt.sum()),matched=int(va.sum()),test_rms_px=m.rms(et[vt]));
                # Holdout never used to select orientation; do not refit before gate.
                if v.sum()>=6 and vt.sum()>=3 and vt.mean()>=.6 and va.sum()>=8 and va.sum()/int(f['candidate_count'])>=.4 and span[1]>.12:
                    R2,off2=alt[:2];hb=ha@m.T.T;pb=hb@B.T@R2.T;eb=np.linalg.norm(pb[:,:2]+off2-q,axis=1)/cal;z,zlim=idx.zg(q-off2);vb=(eb<a.tol_px)&(abs(pb[:,2]-z)<zlim);r.update(status='rescued_candidate',orientation_A=R.tolist(),orientation_B=R2.tolist(),offset_A_px=(off/cal).tolist(),offset_B_px=(off2/cal).tolist(),spots=[dict(spot_id=rr[k]['spot_id'],hkl_A=ha[k].tolist(),hkl_B=hb[k].tolist(),B_pass=bool(vb[k]),heldout=bool(k in test),error_A_px=float(ea[k]),error_B_px=float(eb[k])) for k in np.flatnonzero(va)])
        atomic(cp/(key+'.json'),json.dumps(r,allow_nan=False));cache[key]=r;publish();print(f'{j+1}/{len(targets)} | {r["status"]} | heldout {r["test_matches"]}/{r["test_n"]}',flush=True)
    s=publish();print(json.dumps({k:v for k,v in s.items() if k!='frames'},indent=2));m.sound('ok' if s['rescued_candidates'] else 'warning')
if __name__=='__main__':main()

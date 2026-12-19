"""Upstream methods evaluated in their own action space. No use in policy development."""
from signals import WORK,FOLDS,VOLS,UP
import os,json,zlib,sys,csv,gzip,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(UP))
from baselines.episode import run_episode,all_starts,summarize
from baselines.methods import METHODS
from baselines import bench
NAMES=['quadratic_line_search','hill_climb','coordinate_sweep']
ROOT=WORK/'standard'

def get(v):
    c=Path(os.environ.get('SEM_WORK',WORK))/'cache'/(v+'.npz')
    if c.is_file():
        with np.load(c) as f:
            h=int(f['h'])
            tab={k:f[k] for k in f.files if k.startswith('measure__')}
    else:
        from sem_fastgym.oob_synth import GridImages,GridSynth,load_bundled_fit
        from baselines.tables import scalar_measures,fft_polar_features,_POLAR_TOTAL_CFG
        from signals import DATA
        gi=GridImages(DATA,v,cache_size=1500)
        h=int(gi.half[0])
        syn=GridSynth(gi,load_bundled_fit(v,expected_n_images=len(gi.offsets())-1))
        shape=(2*h+5,)*3
        tab={}
        for i in np.ndindex(shape):
            im=syn.frame(tuple(j-h-2 for j in i))[0]
            m=scalar_measures(im)
            m['polar_total']=float(fft_polar_features(im,polar=_POLAR_TOTAL_CFG)[0])
            if not tab:tab={'measure__'+k:np.empty(shape) for k in m}
            for k,value in m.items():tab['measure__'+k][i]=value
    q=np.arange(-h,h+1)
    tab.update(grid_shape=(2*h+1,)*3,margin=2,z_vals=q,x_vals=q,y_vals=q)
    assert bench.active().accounting=='steps'
    return h,tab

def tune(v):
    h,t=get(v)
    starts=all_starts(t)
    rng=np.random.default_rng(zlib.crc32(('select|'+v).encode()))
    sub=[starts[i] for i in sorted(rng.choice(len(starts),size=96,replace=False))]
    result={}
    for name in NAMES:
        spec=METHODS[name]
        for cap in [25,50]:
            scores=[]
            for params in spec['grid']:
                paths=[run_episode(spec['fn'],params,v,t,p,cap,None) for p in sub]
                s=summarize(paths)['macro']
                scores.append([s['success'],s['mean_frames']])
            result[name+str(cap)]=scores
    return v,result

def test(args):
    v,chosen=args
    h,t=get(v)
    out={}
    with gzip.open(ROOT/(v+'.csv.gz'),'wt',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['volume','arm','cap','z','x','y','outcome','requests','error'])
        for name in NAMES:
            for cap in [25,50]:
                key=name+str(cap)
                spec=METHODS[name]
                params=spec['grid'][chosen[key]]
                results=[]
                for p in all_starts(t):
                    r=run_episode(spec['fn'],params,v,t,p,cap,None)
                    results.append(r)
                    w.writerow([v,name,cap,*(a-h for a in p),r.outcome,r.frames,r.distance(r.final)])
                out[key]=summarize(results)['macro']
    return v,out

def main():
    from lock import verify
    verify()
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','5'))) as pool:
        scores=dict(pool.map(tune,VOLS))
        (ROOT/'tuning.json').write_text(json.dumps(scores))
        chosen={}
        for f in FOLDS:
            indices={}
            for key in scores[VOLS[0]]:
                a=np.mean([scores[v][key] for v in f['train']],axis=0)
                indices[key]=int(np.lexsort((np.arange(len(a)),a[:,1],-a[:,0]))[0])
            for v in f['val']:chosen[v]=indices
        (ROOT/'chosen.json').write_text(json.dumps(chosen,indent=2))
        results=dict(pool.map(test,chosen.items()))
        (ROOT/'results.json').write_text(json.dumps(results,indent=2))
        for key in results[VOLS[0]]:
            print(key,np.mean([results[v][key]['success'] for v in VOLS]),flush=True)
if __name__=='__main__':main()


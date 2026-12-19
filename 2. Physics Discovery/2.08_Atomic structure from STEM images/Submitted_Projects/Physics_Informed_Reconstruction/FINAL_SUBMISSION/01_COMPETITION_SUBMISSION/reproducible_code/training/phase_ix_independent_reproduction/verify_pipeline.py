"""Check 2 (end to end): run the blind pipeline from raw Validation images with the SHIPPED full-library resources
(f3 library, priors.pkl, thickness_regressor.joblib = what produced the frozen Validation candidates) and compare
the top-10 B3+H3 structures, forward-match values, F55 features and frozen-2209 pick with 00_frozen_baseline.
Reads only images, formulas and the frozen candidate files; no labels. usage: verify_pipeline.py N"""
import sys,json,time,pickle,joblib,resource
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).parent))
import pipeline as PL,feat55 as F
from verify_feat55 import booster
from PIL import Image
T=F.T;OUT=T/'Phase_IX_Independent_Training/01_feature_reconstruction';FZ=T/'Phase_IX_Precision_Refined_LightGBM/00_frozen_baseline'
IM=T/'Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits/images'
def main(n):
    B=PL.RT/'00_baseline/models'
    PL.set_resources(pickle.load(open(B/'f3.pkl','rb')),pickle.load(open(B/'priors.pkl','rb')),joblib.load(PL.RT/'06_thickness_regression/thickness_regressor.joblib'))
    PL.pool.models['ET'].steps[-1][1].n_jobs=1
    b=booster();pr=F.Priors(F.load_lib().values())
    ids=sorted(int(p.stem) for p in FZ.glob('[0-9]*.json'))[:n];rows=[]
    for i in ids:
        d=json.load(open(FZ/f'{i}.json'));q=d['best'].get('formula') or json.load(open(FZ/f'{i}.json'))['candidates'][0].get('formula')
        im=np.asarray(Image.open(IM/f'{i}.png'),float);t=time.perf_counter();obs=PL.front(im);tf=time.perf_counter()-t
        q=QF[i];cs,tm=PL.run(im,q,obs)
        old=d['candidates'];same_ids=[c['candidate_id'] for c in cs]==[c['candidate_id'] for c in old]
        dl=max((np.abs(np.array(a['lattice'])-np.array(o['lattice'])).max() for a,o in zip(cs,old)),default=np.nan)
        dfr=max((np.abs(np.array(a['frac'])-np.array(o['frac'])).max() for a,o in zip(cs,old)),default=np.nan)
        dn=max((abs(a['fwd_nrmse']-o['fwd_nrmse']) for a,o in zip(cs,old)),default=np.nan)
        x=F.table(cs,pr);s=b.predict(x,num_threads=1)
        rows.append(dict(sample_id=i,same_ids=same_ids,max_lattice=dl,max_frac=dfr,max_fwd=dn,max_feat=float((x.reset_index(drop=True).astype(float)-pd.DataFrame(d['features'])[F.FEATURES].astype(float)).abs().max().max()) if same_ids else np.nan,
                         same_pick=cs[int(s.argmax())]['candidate_id']==d['best']['candidate_id'],front_s=tf,**tm,maxrss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20))
        print(rows[-1],flush=True)
    r=pd.DataFrame(rows);r.to_csv(OUT/'check2_end_to_end.csv',index=False);print(r.describe().T.to_string())
if __name__=='__main__':
    s=pd.read_csv(T/'06ML_independent_machine_learning/00_baseline/split.csv');QF=s.set_index('sample_id').formula.to_dict()
    main(int(sys.argv[1]))

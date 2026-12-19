"""Check 1 (feature formulas): recompute F55 for the 473 frozen Validation candidate sets (structures already built
by the frozen pipeline) with full-library priors, compare with the stored features and re-score with the frozen
2209 booster. Reads no labels. Output: 01_feature_reconstruction/check1_*.{csv,json}"""
import sys,json,joblib,time
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).parent))
import feat55 as F
T=F.T;OUT=T/'Phase_IX_Independent_Training/01_feature_reconstruction'
sys.path.insert(0,str(T/'Chuhui_Integration_Audit/deps'))
import lightgbm as lgb
def booster():
    m,feats=joblib.load(T/'Phase_IX_Precision_Refined_LightGBM/00_frozen_baseline/picker_lgbm.joblib')
    b=m if isinstance(m,lgb.Booster) else m.booster_
    assert b.feature_name()==F.FEATURES==list(feats);return b
def main():
    t0=time.time();b=booster();pr=F.Priors(F.load_lib().values());rows=[];worst=pd.Series(0.,index=F.FEATURES)
    for p in sorted((T/'Phase_IX_Precision_Refined_LightGBM/00_frozen_baseline').glob('[0-9]*.json'),key=lambda p:int(p.stem)):
        d=json.load(open(p));old=pd.DataFrame(d['features'])[F.FEATURES]
        new=F.table(d['candidates'],pr).reset_index(drop=True)
        diff=(new.astype(float)-old.astype(float)).abs()
        both_nan=new.isna()&old.isna();diff=diff.mask(both_nan,0).fillna(np.inf)
        worst=np.maximum(worst,diff.max())
        s=b.predict(new,num_threads=1)
        rows.append(dict(sample_id=int(p.stem),n=len(new),max_feat_diff=float(diff.values.max()),max_score_diff=float(np.abs(s-np.array(d['scores'])).max()),
                         same_pick=int(d['candidates'][int(s.argmax())]['candidate_id']==d['best']['candidate_id'])))
    r=pd.DataFrame(rows);r.to_csv(OUT/'check1_per_sample.csv',index=False)
    worst.rename('max_abs_diff').to_csv(OUT/'check1_per_feature.csv')
    out=dict(samples=len(r),candidates=int(r.n.sum()),max_feat_diff=float(r.max_feat_diff.max()),max_score_diff=float(r.max_score_diff.max()),
             same_pick=int(r.same_pick.sum()),features_with_diff=worst[worst>1e-9].to_dict(),seconds=round(time.time()-t0,1))
    (OUT/'check1_summary.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
if __name__=='__main__':main()

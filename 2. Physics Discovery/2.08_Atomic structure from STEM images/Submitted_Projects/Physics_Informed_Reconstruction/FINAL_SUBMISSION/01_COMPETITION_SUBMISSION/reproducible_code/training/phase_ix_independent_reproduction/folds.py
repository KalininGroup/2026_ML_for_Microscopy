"""Phase IX-A: 5-fold split of the 2209 Training samples grouped by reduced formula.
Deterministic: formulas ordered by (group size desc, sha256('phaseIXA-5fold/'+formula)), greedily assigned to the
fold with the fewest samples (GroupKFold-style balancing). Reads only sample_id/formula/split; no structure labels.
The 50 B3-weight calibration controls (00_baseline/cv.json) are flagged: their labels tuned the global B3 weights,
so they are excluded from OOF ranker training/evaluation rows (they may still appear in template libraries)."""
import hashlib,json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];T=ROOT.parent
OUT=ROOT/'02_fold_isolation'
def bank3(q):return int(hashlib.sha256(q.encode()).hexdigest(),16)%3
def main():
    s=pd.read_csv(T/'06ML_independent_machine_learning/00_baseline/split.csv')
    assert s.groupby('formula').split.nunique().max()==1
    t=s[s.split=='train'].copy();assert len(t)==2209
    size=t.groupby('formula').size()
    order=sorted(size.index,key=lambda q:(-size[q],hashlib.sha256(('phaseIXA-5fold/'+q).encode()).hexdigest()))
    load=[0]*5;fold={}
    for q in order:
        k=min(range(5),key=lambda j:(load[j],j));fold[q]=k;load[k]+=size[q]
    t['fold5']=t.formula.map(fold);t['bank3']=t.formula.map(bank3)
    ctrl=set(map(int,json.load(open(T/'06ML_independent_machine_learning/00_baseline/cv.json')).values()))
    t['control']=t.sample_id.isin(ctrl)
    assert t.control.sum()==50 and t.groupby('formula').fold5.nunique().max()==1
    t[['sample_id','formula','fold5','bank3','control']].to_csv(OUT/'folds.csv',index=False)
    summary=dict(samples=t.groupby('fold5').size().to_dict(),formulas=t.groupby('fold5').formula.nunique().to_dict(),
                 controls=t.groupby('fold5').control.sum().astype(int).to_dict(),
                 fold5_x_bank3=pd.crosstab(t.fold5,t.bank3).to_dict(orient='index'))
    (OUT/'folds_summary.json').write_text(json.dumps(summary,indent=1,default=int));print(json.dumps(summary,default=int))
if __name__=='__main__':main()

"""Picker trained on the full HF train split (train 2209 out-of-fold + validation 473 + internal 473).
Holdout: 10% of formulas, chosen by sha256(formula) % 10 == 0, never used for training.
Compares, on the holdout: B3+H3 rank 1 | picker trained on the 2209 only | picker trained on all 90%.
Then trains on all 3155 and scores the official test once against the same baselines."""
import sys,hashlib,numpy as np,pandas as pd,json
sys.path.insert(0,'/home/chenchuhuihu/hackthon/bench');import picker_train as pt
O='/home/chenchuhuihu/hackthon/bench/out/'
form={}
for f in ['structures.jsonl','structures_internal_SEALED.jsonl']:
 for l in open('/home/chenchuhuihu/hackthon/data/'+f):x=json.loads(l);form[x['hf_id']]=x['formula']
parts={'train2209':pt.tr,'validation':pt.va,'internal':pt.prep(pd.read_parquet(O+'pick_int.parquet'))}
al=pd.concat([d.assign(src=k) for k,d in parts.items()],ignore_index=True)
al['hold']=al.id.map(lambda i:int(hashlib.sha256(form[i].encode()).hexdigest(),16)%10==0)
ho=al[al.hold];tr90=al[~al.hold]
print('images: all',al.id.nunique(),' train(90%)',tr90.id.nunique(),' holdout(10%)',ho.id.nunique(),' holdout by source',ho.groupby('src').id.nunique().to_dict())
rows=[]
def add(name,d,s=None):r=pt.base(d) if s is None else pt.score(d,s,10,0);rows.append(dict(model=name,**r))
add('B3+H3 rank 1 (old pick)',ho)
m=pt.fit(tr90[tr90.src=='train2209']);add('picker, trained on 2209 only',ho,m.predict(ho[pt.F]))
m=pt.fit(tr90);add('picker, trained on all 90%',ho,m.predict(ho[pt.F]))
print('\nHOLDOUT (10% of formulas, never trained on)');print(pd.DataFrame(rows).to_string(index=False))
# final: all 3155 -> official test, once
te=pt.prep(pd.read_parquet(O+'pick_test.parquet'));rows=[dict(model='Leader MicroscopyGPT (published)',matched=272,official=0.1098,under01=156,changed=None,N=352)]
add('B3+H3 rank 1 (old pick)',te)
m=pt.fit(al[al.src=='train2209']);add('picker, trained on 2209',te,m.predict(te[pt.F]))
m=pt.fit(al);add('picker, trained on all 3155',te,m.predict(te[pt.F]))
import joblib;joblib.dump((m,pt.F),O+'picker_lgbm_full.joblib')
print('\nOFFICIAL TEST (352)');print(pd.DataFrame(rows[-4:] if len(rows)>4 else rows).to_string(index=False))

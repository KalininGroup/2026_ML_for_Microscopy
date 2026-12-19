import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pickle, numpy as np, pandas as pd, warnings, zipfile, re; warnings.filterwarnings('ignore')
from predict import RAW, load_templates, meta, pf
from assemble import *
from xfer import mappings
from evalstruct import to_struct, rmsd_A
P={o['id']:o for o in pickle.load(open('test_preds.pkl','rb'))}
tmpl=load_templates(meta[meta.split=='train'].id.tolist())
ids=meta[meta.split=='test'].id.tolist(); fb=[]
for sid in ids:
    if sid in P: continue
    F=pf(RAW[sid]['q']); best=None
    for T in tmpl:
        ms=mappings(T.comp,F)
        if not ms: continue
        m=min(ms,key=lambda m:sum(abs(Z[s]-Z[e]) for s,e in m.items())); d=sum(abs(Z[s]-Z[e]) for s,e in m.items())
        if best is None or d<best[0]: best=(d,T,m)
    d,T,m=best; els=[m[s] for s in T.els]
    P[sid]=dict(id=sid,L=list(T.L),A=list(T.A),els=els,fr=[list(map(float,x)) for x in T.fr],template=T.id); fb.append(sid)
print('fallback used for',len(fb))
def text(o):
    L,A=o['L'],o['A']; s='%.4f %.4f %.4f\n%.2f %.2f %.2f\n'%(*L,*A)
    for e,f in zip(o['els'],o['fr']): s+='%s %.4f %.4f %.4f\n'%(e,*f)
    return s
df=pd.DataFrame([dict(id=i,a=P[i]['L'][0],b=P[i]['L'][1],c=P[i]['L'][2],alpha=P[i]['A'][0],beta=P[i]['A'][1],gamma=P[i]['A'][2],
    prediction=text(P[i]), fallback=int(i in fb)) for i in ids])
df.to_csv('stem_predictions.csv',index=False)
with zipfile.ZipFile('stem_predictions.csv.zip','w',zipfile.ZIP_DEFLATED) as z: z.write('stem_predictions.csv')
print(df.shape)
# FINAL one-time test score (labels used for scoring only)
ae=[];rm=[]
for i in ids:
    L,A,els,fr=parse_answer(RAW[i]['ans']); tr=to_struct(L,A,els,fr); o=P[i]
    ae.append(abs(o['L'][0]-L[0])); r=rmsd_A(to_struct(o['L'],o['A'],o['els'],o['fr']),tr); rm.append(r[0] if r else np.nan)
ae=np.array(ae); rm=np.array(rm); ok=~np.isnan(rm)
print('TEST a-MAE %.3f  | >0.3: %.3f'%(ae.mean(),(ae>0.3).mean()))
print('TEST RMSD matched %d/%d mean %.3f median %.3f  <0.1 %.2f  <0.2 %.2f (unmatched counted as fail: <0.1 %.2f)'%(ok.sum(),len(rm),np.nanmean(rm),np.nanmedian(rm),(rm[ok]<.1).mean(),(rm[ok]<.2).mean(),(rm[ok]<.1).sum()/len(rm)))

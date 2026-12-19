import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle, numpy as np, pandas as pd, warnings, time; warnings.filterwarnings('ignore')
import predict as P
from predict import RAW, load_templates, meta
from assemble import *
from evalstruct import to_struct, rmsd_A
mode=sys.argv[1]; part=int(sys.argv[2]); tot=int(sys.argv[3]); P.NFIT=120
if mode=='train':
    D=pd.read_pickle('sel_all.pkl'); ids=sorted(D.sid.unique()); rng=np.random.RandomState(11); rng.shuffle(ids); ids=ids[:300]
elif mode=='trainall':
    ids=meta[(meta.split=='train')&(meta.p99>40)].id.tolist()
else:
    ids=meta[meta.split=='test'].id.tolist()
ids=ids[:int(os.environ.get('STEM_LIMIT','1000000'))]; ids=[s for i,s in enumerate(ids) if i%tot==part]
tmpl=load_templates(meta[meta.split=='train'].id.tolist()); out={}; t0=time.time()
for qi,sid in enumerate(ids):
    try: p=P.predict(sid,tmpl,K=150)
    except Exception as e: print('err',sid,e,flush=True); p=None
    if not p or not p.get('ok'): out[sid]=None; continue
    fits=[]
    if mode in ('train','trainall'): L,A,els,fr=parse_answer(RAW[sid]['ans']); tr=to_struct(L,A,els,fr)
    for f in p['fits']:
        d=dict(sc=f['sc'],T=f['T'].id,m=f['m'],a=f['a'],b=f['b'])
        if mode in ('train','trainall'):
            pr=assemble(f['T'],f['m'],f['a'],f['b']); x=rmsd_A(to_struct(pr['L'],pr['A'],pr['els'],pr['fr']),tr); d['rms']=x[0] if x else np.nan
        fits.append(d)
    out[sid]=fits
    if qi%10==0: pickle.dump(out,open('wide_%s_%d.pkl'%(mode,part),'wb')); print(qi,len(ids),int(time.time()-t0),flush=True)
pickle.dump(out,open('wide_%s_%d.pkl'%(mode,part),'wb')); print('done',len(out),flush=True)

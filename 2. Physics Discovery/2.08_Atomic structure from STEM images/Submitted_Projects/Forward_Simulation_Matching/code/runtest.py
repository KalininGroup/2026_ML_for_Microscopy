import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from predict import *
import pickle
ids=meta[meta.split=='test'].id.tolist()
tmpl=load_templates(meta[meta.split=='train'].id.tolist()); out={}
for i,sid in enumerate(ids):
    try:
        p=predict(sid,tmpl,K=40)
    except Exception as e:
        p=None; print('err',sid,e,flush=True)
    if p and p.get('ok'):
        for f in p['fits']: f['T']=f['T'].id
    out[sid]=p
    if i%20==0:
        pickle.dump(out,open('testfits.pkl','wb')); print(i,flush=True)
pickle.dump(out,open('testfits.pkl','wb')); print('done',len(out),flush=True)

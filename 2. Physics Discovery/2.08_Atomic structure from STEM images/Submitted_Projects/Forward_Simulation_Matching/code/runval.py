import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from predict import *
import pickle
seed=int(sys.argv[1]); n=int(sys.argv[2])
ids=meta[(meta.split=='train')&(meta.p99>40)].id.tolist(); rng=np.random.RandomState(100+seed); val=list(rng.choice(ids,n,replace=False))
tmpl=load_templates(meta[meta.split=='train'].id.tolist()); out={}
for sid in val:
    p=predict(sid,tmpl,K=40)
    if p and p.get('ok'):
        for f in p['fits']: f['T']=f['T'].id     # store ids only
    out[sid]=p
pickle.dump(out,open('valfits_%d.pkl'%seed,'wb')); print('done',seed,len(out))

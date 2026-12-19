"""Unsupervised classification of Si environments (GMM on local-geometry descriptors, BIC picks the number of classes)."""
import json, numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
R=json.load(open('si_sites.json'))
feat=['d1','d2','d3','d4','d5','gap','nloc','nSi_near']
X=np.array([[r[f] for f in feat] for r in R],float); X[:,6]=np.minimum(X[:,6],25)
Z=StandardScaler().fit_transform(X)
bics=[]; models=[]
for k in range(2,9):
    g=GaussianMixture(k,covariance_type='full',n_init=5,random_state=0).fit(Z); bics.append(g.bic(Z)); models.append(g)
kbest=int(np.argmin(bics))+2; g=models[kbest-2]; lab=g.predict(Z); prob=g.predict_proba(Z).max(1)
print('BIC by k:',dict(zip(range(2,9),np.round(bics,0))),' -> k =',kbest)
out=[]
for c in range(kbest):
    m=lab==c; mu=X[m].mean(0)
    out.append(dict(cls=c,n=int(m.sum()),frac=round(float(m.mean()),3),**{f:round(float(v),2) for f,v in zip(feat,mu)},mean_conf=round(float(prob[m].mean()),2)))
out.sort(key=lambda o:-o['n'])
for o in out: print(o)
for r,l,p in zip(R,lab,prob): r['cls']=int(l); r['p']=float(p)
json.dump(dict(features=feat,k=kbest,bic=bics,classes=out),open('si_classes.json','w'),indent=1,default=float); json.dump(R,open('si_sites.json','w'),default=float)

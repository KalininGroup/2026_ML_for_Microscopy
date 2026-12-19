import numpy as np,json,gzip,sys,itertools,hashlib,math
from pathlib import Path
from collections import Counter
def feature(d):
 # RMSE bins limit preference for sub-gray differences. k frequency is conditional on reduced counts, prototype prior conditional on k.
 C=d['C'];import pickle
 if d['fold'] not in pools:pools[d['fold']]=pickle.load(open('models/f%d.pkl'%d['fold'],'rb'))['km']
 km=pools[d['fold']];import re
 nu=tuple(sorted(map(int,re.findall(r'\d+',d['q']))))
 vals=[]
 for c in C:
  k=c['k'];p=km[nu,k]+.5
  lk=-np.log(p/(sum(v for (n,_),v in km.items() if n==nu)+6))
  pr=c['prior']+np.log(p/(sum(km.values())+1))
  vals.append([round(c['rmse']*2)/2,c['period'],lk,pr,c['metric'],c['area'],c['bond'],c['coord'],c['complexity'],c['scatter']])
 return np.array(vals)
pools={}
def ordering(d,b):
 C=d['C'];F=feature(d);res={};b=np.array(b);typ=np.array([c['kind'] for c in C])
 def order(k,score,mask):
  seq=np.argsort(score,kind='stable');res[k]=[int(i) for i in seq if mask[i]]
 all_=np.ones(len(C),bool);I=typ=='I';P=typ=='C';base=[i for i,c in enumerate(C) if c['kind']=='I']
 res['B0']=base
 for k,m in enumerate([1,2,3,4,6,10]):
  order('R'+str(k),F[:,:m]@b[:m],all_)
 s=F@b;pre=s.copy()
 for i,c in enumerate(C):
  if c['kind']=='C':pre[i]+=b[6:8]@(np.array(c['base'])-F[i,6:8])
 # Image route reranks observed lattices by best compatible template on that lattice.
 support={j:min([s[i] for i,c in enumerate(C) if c['l']==j and c['kind']=='C']+[1000.]) for j in range(len(d['lat']))}
 joint=np.array([.45*s[i]+.55*min(support[c['l']],s[i]+6) for i,c in enumerate(C)])
 order('B1',joint,I);order('B2',joint,~P);order('B3',pre,P);order('B4',pre,all_)
 # B5 asks for a complete structure. Reward agreement with observed period and image route.
 si={j:min([s[i] for i,c in enumerate(C) if c['l']==j and c['kind']!='C']+[s.min()+4]) for j in range(len(d['lat']))}
 final=s+np.array([.2*max(0,min(si[c['l']]-s.min(),5)) for c in C])
 order('B5',final,P)
 for k in ['A','B']:order('weak'+k,joint,I|(typ==k))
 order('weakC',s,P)
 return res,F,final
def calibrate():
 from score import error,V
 from template import generate
 lib=json.load(open('lib.json'));data=[]
 for t,i in json.load(open('cv.json')).items():
  d=json.load(gzip.open('pred/'+t+'.gz'));e=lib[i];T=np.array(e['L'])[:2,:2]
  assert i not in map(str,__import__('pickle').load(open('models/f%d.pkl'%d['fold'],'rb'))['ids'])
  ok=[error(np.array(l['L']),T,V).min()<.045 for l in d['lat']]
  # Reward correct lattice, Wyckoff identity and consistent number of columns. Never optimize on validation.
  target=np.array([ok[c['l']]*(1+.5*(c.get('wp')==e['L2'])+.25*(len(c['uv'])==e['M'])) for c in d['C']])
  data.append((feature(d),target,d['fold']))
 grid=[]
 for per,chem,prior,metric,phys,complexity in itertools.product([0,.3,1],[0,.6,2],[.3,1,2],[2,7],[.2,1],[.08,.35]):
  grid.append([1,per,chem,prior,metric,metric*.45,phys,phys*.5,complexity,5])
 g=np.array(grid);scores=np.zeros((3,len(g)));n=np.zeros(3)
 for F,T,f in data:scores[f]+=T[(F@g.T).argmin(0)];n[f]+=1
 scores/=n[:,None];j=scores.mean(0).argmax()
 json.dump(dict(weights=grid[j],folds=n.tolist(),criterion=scores[:,j].tolist()),open('weights.json','w'));print(grid[j],n,scores[:,j])
 np.savetxt('fold_scores.csv',np.c_[g,scores.T],delimiter=',',header='image,period,k,prior,metric,area,bond,coord,complexity,scatter,f0,f1,f2',comments='')
if __name__=='__main__':
 if 'cv' in sys.argv:calibrate()
 else:
  b=json.load(open('weights.json'))['weights'];out=Path('rank');out.mkdir(exist_ok=True)
  for p in sorted(Path('pred').glob('*.gz')):
   if p.stem.startswith('cv'):continue
   d=json.load(gzip.open(p));r,F,s=ordering(d,b)
   (out/p.name).write_bytes(gzip.compress(json.dumps(dict(order=r,F=F.tolist(),s=s.tolist())).encode()))

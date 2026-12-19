from paths import *
import numpy as np,pandas as pd
sys.path[:0]=[str(R.resolve())]
from periodic_origin_evaluator import align,V as U,error
from score import params,evaluate
from types import SimpleNamespace as NS
from joint_candidate_ranking import ordering
lib=json.load(open(R/'lib.json'));props=pd.read_csv(R/'element_properties_complete.csv').set_index('element')
import re,template
b=json.load(open(R/'weights.json'))['weights']
pools={}
import pickle
for f in range(4):pools[f]=pickle.load(open(R/f'models/f{f}.pkl','rb'))
import joint_candidate_ranking as jr;jr.pools.update({f:p["km"] for f,p in pools.items()})
def physical(d,i):
 f=d['fold'];assert i not in pools[f]['ids']
 order,F,fin=ordering(d,b);ranks={k:{v:j+1 for j,v in enumerate(seq)} for k,seq in order.items()};features=[];structs=[]

 freq={h['gid']:h['n'] for h in pools[f]['templates']};el=re.findall('[A-Z][a-z]?',d['q'])
 assert el==re.findall('[A-Z][a-z]?',d['q'])
 for j,c in enumerate(d['C']):
  l=c['l'];L=np.array(d['lat'][l]['L']);a,bb,g=params(L);e=lib[str(c['source'])] if 'source' in c else {};Y0=np.array(c['Y']);n=Y0.sum();N=Y0.sum(0);p=props.loc[el]
  feats=dict(sample_id=i,candidate_id=j,formula=d['q'],generation_path=c['kind'],rmse=c['rmse'],initial_rmse=c.get('pre'),a=a,b=bb,gamma=g,area=abs(np.linalg.det(L)),period_index=l,area_ratio=abs(np.linalg.det(L)/np.linalg.det(d['lat'][d['b']]['L'])),layer_group=c.get('layer'),plane=e.get('plane'),wp=c.get('wp'),gp=c.get('gp'),orbit_count=len(e.get('orbits',[])),dxy=e.get('dxy'),dz=e.get('dz'),frequency=freq.get(c.get('gp')),atoms=n,columns=len(Y0),max_overlap=Y0.sum(1).max(),k=c['k'],mean_Z=N@p.Z/n,radius=N@p.covalent_A/n,EN=N@p.Electronegativity/n,h=c.get('h'),c=c.get('c'),gap=c['c']-c['h'] if e else None,layers=e.get('nlayers'),mirror=c.get('mirror'),B5_score=fin[j] if e else None)
  feats.update(zip('image periodicity k_cost prototype_cost metric area_cost bond coordination complexity scatter'.split(),F[j]))
  for k,m in enumerate([1,2,3,4,6,10]):feats['R'+str(k)]=F[j,:m]@b[:m]
  if e:feats['B3_score']=feats['R5']+np.dot(b[6:8],np.array(c['base'])-F[j,6:8])
  for k in ['B0','B3','B5','R5']:feats[k+'_rank']=ranks[k].get(j)
  features.append(feats)
  structs.append(json.dumps(dict(sample_id=i,candidate_id=j,L=L.tolist(),formula=d['q'],**c),separators=(',',':')))
 return features,structs
def finish(x):
 g=x.groupby('sample_id',sort=False);x['rmse_delta']=x.rmse-g.rmse.transform('min')
 for k in ['rmse','bond','prototype_cost']:x[k+'_rank']=g[k].rank()
 return x

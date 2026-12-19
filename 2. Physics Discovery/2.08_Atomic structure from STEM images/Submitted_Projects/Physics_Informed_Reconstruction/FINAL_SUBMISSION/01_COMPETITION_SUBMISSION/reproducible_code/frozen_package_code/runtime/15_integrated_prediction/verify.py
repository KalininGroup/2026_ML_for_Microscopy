from export_frame import standard
from pathlib import Path
import pandas as pd,numpy as np,json
for n in [200,400]:
 p=Path('15_integrated_prediction')/str(n)/'predictions.json';data=json.load(open(p))
 for t in data:
  a=np.array(t['lattice']);x=np.array(t['frac']);L,f=standard(a[:2,:2],x);b=a.copy();b[:2,:2]=L
  def dist(x,a):
   r=x[:,None]-x;return np.linalg.norm((r-r.round())@a,axis=2)
  assert np.allclose(dist(x,a),dist(f,b)) and np.linalg.det(b)>0
  t.update(lattice=b.tolist(),frac=f.tolist())
 p.write_text(json.dumps(data))
 o=Path('12_multi_objective_ranking')/str(n);q=pd.read_csv(o/'paired.csv');q.loc[q.hit==1,'reason']='success';q.to_csv(o/'paired.csv',index=False)
 q=q[q.model=='ML2'];q.reason.value_counts().to_csv(o/'attribution.csv');q[q.hit==0].to_csv(o/'failures.csv',index=False)
 print(n,len(data))

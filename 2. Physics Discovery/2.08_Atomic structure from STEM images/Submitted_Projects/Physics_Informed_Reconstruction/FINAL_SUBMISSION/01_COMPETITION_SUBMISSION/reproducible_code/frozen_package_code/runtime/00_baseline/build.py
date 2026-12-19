from template import *
from physics import E
import pickle
lib=json.load(open(Path(__file__).resolve().parent/'lib.json'));cv={}
def formula(a):return ''.join(e+str(a['names'].count(e)//a['k']) for e in sorted(a['elements'].values()))
def fold(q):return int(hashlib.sha256(q.encode()).hexdigest(),16)%3
def build(f):
 data=[a for a in lib.values() if f==3 or fold(formula(a))!=f]
 g=defaultdict(list);inst=defaultdict(list);contacts=[];cn=[];km=Counter()
 for a in data:
  L,s,x=generate(a);r=np.array([E[e][1] for e in s]);z=np.array(a['z_centered']);m=L[:2,:2]
  d=distances(x,L);d=np.hypot(d,z[:,None]-z);np.fill_diagonal(d,100);rat=d/(r[:,None]+r)
  contacts.extend(rat.min(1));cn.extend((rat<1.25).sum(1));km[tuple(a['stoich']),a['k']]+=1
  if f<3:
   geom=geo(a);G=g[a['L2']];id0=next((h for h,v in G if same(v,geom)),None)
   if not id0:id0='G'+key([a['L2'],len(G)]);G.append((id0,geom))
  else:id0=a['L3']
  inst[id0].append(a)
 out=[]
 for gid,rows in inst.items():
  med=np.median([r['h'] for r in rows]);e=min(rows,key=lambda a:abs(a['h']-med));L,s,x=generate(e)
  r=np.mean([E[i][1] for i in s]);area=abs(np.linalg.det(L[:2,:2]))
  # Finite difference of exact affine Wyckoff operator for each independent in-plane variable.
  pars=[a['parameters'][:] for a in e['orbits']];modes=[]
  for j,o in enumerate(e['orbits']):
   for k in range(len(pars[j])):
    pars[j][k]+=.001;u=generate(e,pars=pars)[2];pars[j][k]-=.001;v=(u[:,:2]-x[:,:2]);v-=np.rint(v)
    if np.linalg.norm(v)>1e-6:modes.append(v*1000)
  out.append(dict(e=e,gid=gid,n=len(rows),radius=r,x=x[:,:2],L=L[:2,:2],area=area,modes=modes,gap=np.median([a['v'] for a in rows]),h=med))
 store=dict(templates=out,contact=float(np.median(contacts)),cn=float(np.median(cn)),km=km,ids=[a['sid'] for a in data])
 pickle.dump(store,open('models/f%d.pkl'%f,'wb'));print(f,len(data),len(inst),len(set(a['L2'] for a in data)),store['contact'],store['cn'],flush=True)
if __name__=='__main__':
 for f in [3,0,1,2]:build(f)

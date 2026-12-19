import sys,os
sys.path.insert(0,'.')
from rank import *
import itertools,re,pickle
from collections import Counter,defaultdict
from scipy.optimize import linear_sum_assignment
from thickness import elements,pr
from PIL import Image
from joint_candidate_generator import center,foldimg,imagefit
from template import generate
from complete_structure_generator import contact
root=Path('10_ML2_candidate_pool');exp=Path('13_training_scale_expansion')
lib=json.load(open(R/'lib.json'));models,colsH,table,med=joblib.load('06_thickness_regression/thickness_regressor.joblib')
def heights(x):
 chem={}
 for q in x.formula.unique():
  p=pr.loc[elements(q)];chem[q]=[p.covalent_A.mean(),p.covalent_A.min(),p.covalent_A.max(),p.Z.mean(),p.Electronegativity.mean()]
 xx=pd.DataFrame(x.formula.map(chem).tolist(),columns=['r','rmin','rmax','Z','en'],index=x.index)
 xx=xx.assign(area=x.area,small=np.minimum(x.a,x.b),large=np.maximum(x.a,x.b),layers=x.layers,group=x.layer_group,orbit=x.orbit_count)
 a=np.column_stack([xx[colsH].values,x.wp.to_numpy()[:,None]==table.index.to_numpy()])
 return models['ET'].predict(a)
def source(split):
 if split=='val':return A/'validation/validation_candidate_structures.jsonl.gz',load_features(pd.read_parquet(A/'validation/validation_candidate_features.parquet'),'validation')
 d=D[7] if split=='train' else exp
 x=pd.read_parquet(d/'training_oof_candidates.parquet')
 return d/'training_structures.jsonl.gz',load_features(x,'train') if split=='train' else x.merge(pd.read_parquet(exp/'train.parquet'),on=['sample_id','candidate_id'],validate='1:1')
def digest(a):return hashlib.sha256(json.dumps(a,separators=(',',':')).encode()).hexdigest()[:32]
def hashes(t):
 L=np.asarray(t['L']);x=np.asarray(t['xy']);z=np.array(t['z']);e=t['elements']
 if not np.isfinite(np.r_[L.ravel(),x.ravel(),z,t['c']]).all() or len(e)!=len(x) or len(z)!=len(e) or np.ptp(z)>=t['c'] or abs(np.linalg.det(L))<.01:return None
 if Counter(e)!=Counter(elements(t['formula'])*t['k']):return None
 diff=x[:,None]-x;diff-=diff.round();d2=np.sum((diff@L)**2,axis=2)+(z[:,None]-z)**2;np.fill_diagonal(d2,99)
 if d2.min()<.2**2:return None
 # Fixed basis fingerprint modulo common origin, permutation and reversal of slab normal
 G=np.rint((L@L.T)*1e7).astype(int).tolist();xu=np.rint(diff*1e7).astype(int)%10000000;zu=np.rint((z-z.mean())*1e7).astype(int).tolist()
 anchors=[j for j,s in enumerate(e) if s==min(e)]
 pts=[[(s,*v) for s,v in zip(e,xu[:,j].tolist())] for j in anchors]
 p=digest([G,min(sorted(a) for a in pts)])
 h=digest([G,round(t['c']*1e7),min(sorted((v,k*b) for v,b in zip(a,zu)) for a in pts for k in [1,-1])])
 return p,h
def refine(t,im):
 e=lib[str(t['source'])];U=np.array(t['U']);x=np.array(t['xy']);z=np.array(t['z']);L=np.asarray(t['L'])
 modes=[];zm=[];pars=[o['parameters'][:] for o in e['orbits']];x0=generate(e)[2]
 for j,p in enumerate(pars):
  for k in range(len(p)):
   p[k]+=.0001;dif=generate(e,pars=pars)[2]-x0;p[k]-=.0001;dif-=dif.round()
   if np.linalg.norm(dif[:,:2])>1e-8 and np.linalg.norm(dif[:,2])<1e-9:modes.append(dif[:,:2]@U*10000)
   elif np.linalg.norm(dif[:,2])>1e-8 and np.linalg.norm(dif[:,:2])<1e-9:zm.append(dif[:,2]*10000)
 if modes:
  cache=foldimg(im,L);w=np.array(t['w'])
  for step in [.008,.003,.001]:
   xs=[x]+[x+s*step*m for s in (-1,1) for m in modes];pairs=[(center(a,e['overlap']),w) for a in xs]
   loss,shift=imagefit(cache,pairs);ix=loss.argmin();x=xs[ix]
  if loss[ix]+1.e-6<t['rmse']:yield 'XY',dict(t,xy=(x%1).tolist(),uv=(pairs[ix][0]%1).tolist(),rmse=float(loss[ix]),shift=shift[ix].tolist())
 if len(zm)>1:
  # remove uniform translation and pure thickness, remain inside span of allowable z modes
  Z=np.array(zm).T;Z-=Z.mean(0);Z=Z@np.linalg.pinv(Z)
  for j,m in enumerate(zm):
   a=Z@m
   if np.linalg.norm(z)>1e-9:a-=Z@z*(a@z)/max(z@Z@z,1e-12)
   if np.linalg.norm(a)<1e-6:continue
   for s in [-1,1]:
    zz=z+s*.09*a/abs(a).max()
    yield 'Z'+str(j)+str(s),dict(t,z=zz.tolist(),h=float(np.ptp(zz)))
def complete(t,templates):
 # Transfer the training template's z pattern via one species-constrained column bijection
 u=np.array(t['uv']);Y=t['Y'];L=np.array(t['L']);cand=[]
 for r in templates:
  if sorted(r['Y'])!=sorted(Y):continue
  v=np.array(r['uv']);bad=(np.array(Y)[:,None]!=r['Y']).any(2)
  for b in np.where(~bad[0])[0]:
   d=u[:,None]-v-(u[0]-v[b]);d-=d.round();dist=np.linalg.norm(d@L,axis=-1)+bad*1e5;ii,jj=linear_sum_assignment(dist)
   if dist[ii,jj].max()>.38:continue
   idx=np.argsort(jj)[np.array(lib[str(r['source'])]['overlap'])];x=u[idx]
   cand.append((dist[ii,jj].mean()+.02*r['rmse'],dict(t,xy=x.tolist(),z=r['z'],elements=r['elements'],h=r['h'],c=r['c'],donor=r['candidate_id'])))
   break
 return [a for _,a in sorted(cand,key=lambda v:v[0])[:3]]
def query(rows,frame,im):
 i=rows[0]['sample_id'];I=frame.set_index('candidate_id');b=int(I.B3_rank.idxmin());b5=int(I.B5_rank.idxmin());best=I[I.c.notna()].nsmallest(3,'R5_rank').index.tolist()
 chosen=sorted(set([b,b5]+best));P=I.loc[chosen];hh=dict(zip(chosen,heights(P)))
 templates=[r for r in rows if 'z' in r];byl=defaultdict(list)
 for t in templates:byl[t['l']].append(t)
 result=[];ids={};data=[]
 def put(t,tag,base,par):
  cid=t['candidate_id'];uid=str(cid) if tag=='R5' else str(cid)+'_'+tag
  hv=hashes(t) if 'z' in t else None;ph,h=hv or ('','')
  if h:ids.setdefault(h,uid)
  data.append([i,uid,cid,tag,base,par,ph,h,ids.get(h),bool(h),t.get('c'),np.ptp(t['z']) if h else None,t.get('rmse'),t.get('donor')])
  result.append(dict(t,uid=uid,valid=bool(h)))
 for t in rows:
  j=t['candidate_id'];put(t,'R5','R5',None)
  if 'z' not in t:
   for k,a in enumerate(complete(t,byl[t['l']])):put(a,'D'+str(k),'2D',str(j))
  if j not in chosen:continue
  h,v,c=hh[j];e=lib[str(t['source'])];zn=np.array(e['z_normalized']);z=np.array(t['z'])
  if t['h']<1e-8:h=0.
  variants=[('R',t)]
  if j==b:
   bt=dict(t,z=(z*t['h0']/max(t['h'],1e-9)).tolist(),c=t['c15'],h=t['h0']);put(bt,'B3','B3',str(j));variants.append(('B',bt))
  for prefix,a in variants:
   zz=np.array(a['z']);h0=a['h'];v0=a['c']-h0;scaled=zz*h/max(h0,1e-9);parent=str(j)+('_B3' if prefix=='B' else '')
   for k,(new,cc) in enumerate([(scaled,h+v0),(zz,h0+v),(scaled,h+v),(zz,c),(zn*h,h+v0),(z*h/max(t['h0'],1e-9),h*t['h']/max(t['h0'],1e-9)+v)],1):
    put(dict(a,z=new.tolist(),h=float(np.ptp(new)),c=float(cc)),prefix+'H'+str(k),prefix,parent)
  for tag,a in refine(t,im):put(a,tag,'opt',str(j))
 return result,data
fields='sample_id uid candidate_id tag base parent projection_hash structure_hash canonical valid c2 h2 rmse2 donor'.split()
def main(split):
 src,x=source(split);out=root/split;out.mkdir(exist_ok=True);data=[];g=x.groupby('sample_id')
 with gzip.open(out/'pool.jsonl.gz','wt',compresslevel=2) as w:
  for n,(i,rs) in enumerate(itertools.groupby(map(json.loads,gzip.open(src)),lambda t:t['sample_id'])):
   im=np.array(Image.open(next(H.glob('02*/images'))/f'{i}.png'),float)
   res,d=query(list(rs),g.get_group(i),im);data.extend(d)
   for a in res:w.write(json.dumps(a,separators=(',',':'))+'\n')
   if n%50==0:print(split,n,flush=True)
 df=pd.DataFrame(data,columns=fields);df.to_parquet(out/'index.parquet',index=False)
 print(df.groupby('tag').valid.agg(['size','sum']),df.structure_hash.nunique())
if __name__=='__main__':main(sys.argv[1])

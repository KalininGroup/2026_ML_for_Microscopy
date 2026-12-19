import sys,json,gzip,itertools,numpy as np,pandas as pd
from pathlib import Path
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(Path('run').resolve()))
from score import V,error,wrap,norm
def align(T,x,L,y,tx=None,ty=None,metric=.045,cut=.125,three=False):
 # One integer basis, one global shift, one bijection. For slabs z may reverse.
 if len(x)!=len(y) or not len(x):return None
 T,x,L,y=map(np.asarray,(T,x,L,y));bad=np.zeros((len(x),len(x)),bool) if tx is None else (np.asarray(tx)[:,None]!=np.asarray(ty)).any(2)
 if np.any(bad.all(1)):return None
 best=None
 for U in V[error(L,T,V)<metric]:
  w=y[:,:2]@np.linalg.inv(U);d=x[:,None,:2]-w
  for anchor in np.where(~bad[0])[0]:
   f=wrap(d-d[0,anchor]);e=norm(f@T)+bad*1e4
   if e.min(1).max()>cut*2+1e-9:continue
   for sign in ([1,-1] if three else [1]):
    z=x[:,None,2]-sign*y[:,2] if three else np.zeros_like(e)
    a,b=linear_sum_assignment(np.hypot(e,z-z[0,anchor]))
    if bad[a,b].any():continue
    shift=d[0,anchor]+f[a,b].mean(0);dz=z[a,b]-z[a,b].mean();xy=norm(wrap(d[a,b]-shift)@T);dist=np.hypot(xy,dz)
    if dist.max()>cut+1e-9:continue
    key=(dist.max(),np.mean(dist**2)**.5)
    if best is None or key<best[:2]:best=(*key,U.tolist(),shift.tolist(),b.tolist(),np.mean(xy**2)**.5,np.mean(dz**2)**.5,sign)
 return best
def tests():
 T=np.diag([4.,5.]);x=np.array([[.07,.1,0.],[.26,.28,.6],[.74,.41,-.5],[.12,.83,.1],[.12,.83,.5]])
 e=np.array([6,6,8,9,9]);out=[]
 def project(y,z,scatter):
  u,g=np.unique(np.round(y[:,:2]%1,8),axis=0,return_inverse=True)
  a=np.array([np.bincount(z[g==i],minlength=11) for i in range(len(u))])
  return u,((a>0)@np.arange(11)**1.8).round(8)[:,None] if scatter else a
 def case(name,y,z,expected,L=T,supercell=False):
  strict=np.array_equal(x,y) and np.array_equal(e,z) and np.array_equal(L,T)
  xx,ee=x,e
  if supercell:xx=np.vstack([x,x+[1,0,0]])/[2,1,1];ee=np.tile(e,2)
  TL=L if supercell else T
  hits=[strict,align(TL,xx,L,y,ee[:,None],z[:,None],three=True) is not None]
  for mode in [False,True]:
   a,b=project(xx,ee,mode);c,d=project(y,z,mode)
   hits.append(align(TL,a,L,c,b,d) is not None)
  assert list(map(int,hits))==expected,(name,hits)
  out.append([name,*map(int,hits),True])
 yes=[0,1,1,1];no=[0]*4
 case('identity',x,e,[1]*4);case('translation',x+[.33,-.15,.4],e,yes)
 y=x.copy();y[1,0]+=.14;case('single_move',y,e,no)
 case('reorder',x[::-1],e[::-1],yes);case('same_species_swap',x[[1,0,2,3,4]],e,yes);case('distinct_swap',x,e[[2,1,0,3,4]],no)
 U=np.array([[1,1],[0,1]]);case('basis',np.c_[x[:,:2]@np.linalg.inv(U),x[:,2]],e,yes,U@T)
 case('rotation',x,e,yes,T@[[0,1],[-1,0]]);case('reflection',x,e,yes,T@np.diag([-1,1]))
 case('supercell',np.vstack([x,x+[1,0,0]])/[2,1,1],np.tile(e,2),yes,np.diag([2,1])@T,True)
 y=x.copy();y[0,2]+=.8;case('same_projection',y,e,[0,0,1,1]);case('collapsed_Z',x[:-1],e[:-1],[0,0,0,1])
 pd.DataFrame(out,columns='control strict crystal projection scattering passed'.split()).to_csv('evaluator_equivalence_tests.csv',index=False)
if __name__=='__main__':
 tests();p=Path('../10_checkpoint3A');K={i:t for t,i in json.load(open('keys.json')).items()}
 a=pd.read_csv(p/'all_origin_sensitivity.csv');a=a[(a.exp=='E3')&(a.orig_historical==0)&(a.expanded_historical==1)]
 m=next(Path('../..').glob('03_phys*'));O=json.load(open(m/'data/observations.json'));Y=json.load(open(m/'data/labels.json'));s=pd.read_csv(p/'sample_level_error_decomposition.csv').set_index('sid');rows=[]
 for i in a.sid:
  r=json.load(gzip.open(p/'oracle/pred/E3'/(K[i]+'.json.gz')))['E3'];o=O[i];T=np.array(o['L']);x=np.array(o['uv']);y=np.array(r['Y'][r['historical'][0]])
  b=align(T,x,T,x,Y[i]['y'],y,metric=1e-7)
  rows.append([i,o['q'],s.loc[i,'extra'],*(b[:5] if b else [None]*5),int(np.array_equal(y,Y[i]['y'])),int(bool(b)),int(bool(b and b[0]<1e-6)),int(bool(b and b[0]<=.01)),'unknown_no_z'])
 df=pd.DataFrame(rows,columns='sid q extra max_A rms_A basis global_shift permutation strict projected exact within_001 crystal'.split());assert len(df)==46
 df.to_csv('additional_46_matches_audit.csv',index=False);print(df.groupby('extra')[['strict','projected','exact','within_001']].sum(),df.max_A.describe())

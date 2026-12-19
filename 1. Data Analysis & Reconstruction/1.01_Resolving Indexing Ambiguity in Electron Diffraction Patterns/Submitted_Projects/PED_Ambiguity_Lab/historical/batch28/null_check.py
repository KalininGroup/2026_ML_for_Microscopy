"""Diagnostics: branch-exchange symmetry, exact indistinguishability and 
radially stratified orbit-wise intensity scrambling. Not calibrated FDR.
"""
from evaluate import *
from collections import Counter
def null_y(i,rg):
 a=DATA[i];y=np.log(a['I']);h=a['h'];q=(np.linalg.norm(h@g.B.T,axis=1)+np.linalg.norm((h@g.T.T)@g.B.T,axis=1))/2
 groups=a['groups'];ix=[np.array([x==o for x in a['orbits']]) for o in groups]
 means=np.array([y[z].mean() for z in ix]);radii=np.array([q[z].mean() for z in ix])
 # shuffle orbit means within radial halves, keep within-orbit residuals.
 bins=np.array_split(np.argsort(radii),2);perm=np.arange(len(ix))
 for b in bins:perm[b]=rg.permutation(b)
 result=y.copy()
 for j,z in enumerate(ix):result[z]+=means[perm[j]]-means[j]
 return result
def worker(i):
 a=DATA[i];P=np.load(O/'templates'/f'base_{i}.npz')['pred']
 v=check(i,P,SCEN[0]);lab,de,ra,rb,ag=verdict(v)
 vv=check(i,P[::-1],SCEN[0]);lab2,de2,ra2,rb2,ag2=verdict(vv)
 assert np.allclose(v.test_A,vv.test_B) and np.allclose(v.test_B,vv.test_A)
 assert np.allclose(v.rms_A,vv.rms_B)
 v0=check(i,np.stack([P[0],P[0]]),SCEN[0]);assert verdict(v0)[0] not in ('A','B')
 rng=np.random.default_rng(91521+i);rows=[]
 for rep in range(25):
  yy=null_y(i,rng);v=check(i,P,SCEN[0],override=yy);vl,delta,aa,bb,agree=verdict(v)
  rows.append(dict(frame=i,rep=rep,verdict=vl,delta=delta,RMS_A=aa,RMS_B=bb,actual_base=lab,actual_delta=de))
 return rows
if __name__=='__main__':
 t=time.time();rows=[];ids=sorted(set(DATA)-PREV)
 with ProcessPoolExecutor(max_workers=6) as ex:
  fut={ex.submit(worker,i):i for i in ids}
  for j,f in enumerate(as_completed(fut),1):
   rows.extend(f.result())
   if j%20==0 or j==len(ids):print('scramble controls',j,'/',len(ids),'seconds',round(time.time()-t,1),flush=True)
 d=pd.DataFrame(rows);d.to_csv(O/'radial_orbit_null.csv',index=False);x=d.assign(selected=d.verdict.isin(['A','B'])).groupby('rep').selected.sum()
 print('null mean selected',x.mean(),'max',x.max(),'of',len(ids),'per replicate',flush=True)

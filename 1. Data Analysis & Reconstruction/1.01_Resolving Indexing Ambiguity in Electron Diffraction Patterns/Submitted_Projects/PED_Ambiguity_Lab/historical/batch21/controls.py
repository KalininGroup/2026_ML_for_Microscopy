"""Known-truth geometric simulations and exact metric null; same protocol for all methods."""
import anchor_eval as ev
from anchor_eval import *
DIRECT=np.linalg.inv(B).T;DIRECT[:,2]*=np.linalg.norm(DIRECT[:,0])/np.linalg.norm(DIRECT[:,2]);BEQ=np.linalg.inv(DIRECT).T
u,_,vt=np.linalg.svd(BEQ@T@np.linalg.inv(BEQ));UEQ=u@vt
assert np.allclose((BEQ@T).T@(BEQ@T),BEQ.T@BEQ,atol=1e-12)
assert np.linalg.det(UEQ)>0
METHODS=('position','graph','anchor_graph','anchor_position_graph')
eligible=[i for i in profiles if i not in PILOT]
rng=np.random.default_rng(210000);templates=[]
for rank in (2,3):
 pool=[i for i in eligible if metadata[i]['rank']==rank and metadata[i]['prior_candidate']]
 templates.extend(map(int,rng.choice(pool,min(20,len(pool)),replace=False)))
def inverse(r,y,mo):
 target=y@np.linalg.inv(mat(mo['x'])).T;q=target.copy();th=np.array(mo['theta'])
 for _ in range(15):q=target-features(q,q+r['beam']-[255.5,-255.5])@th
 return q
def synthetic(i):
 r=profiles[i];mo=calm[fold.get(i,i%5)];y=correction(r,r['q'],mo);n=len(y);rg=np.random.default_rng(821000+i)
 fitv=pair(r,y,robust=True,double=True)
 H=np.c_[np.ones(n),r['h']];res=y-H@np.linalg.lstsq(H,y,rcond=None)[0];rm=np.sqrt(np.mean((res**2).sum(axis=1)))
 target=min(np.sqrt(np.mean((f[3]**2).sum(axis=1))) for f in fitv);res*=max(.5,min(3,target/max(rm,.05)))
 signs={g:rg.choice([-1.,1.]) for g in r['groups']};rn=res*np.array([signs[g] for g in r['orbits']])[:,None];ideal=rg.normal(0,.15,(n,2));dvec=rg.choice([-1.,1.],3)*np.array([.003,.003,.002])
 out=[]
 for b,branch in enumerate('AB'):
  R,o,*_=fitv[b];lab=r['gs'][b]@R.T;gate=float(np.mean(physics(r['gs'][b],R[2])<=0))
  for mode,err in [('ideal_0.15px',ideal),('empirical_plus_calibration_stress',rn)]:
   yn=lab[:,:2]+o+err;raw=inverse(r,yn,mo)
   if mode!='ideal_0.15px':raw=raw@mat(dvec).T
   corrected=correction(r,raw,mo)
   oo,st=protocol(r,[('nominal',raw),('crossfit',corrected)],METHODS)
   for m,v in st.items():out.append(dict(frame=i,truth=branch,mode=mode,method=m,n=n,truth_gate=gate,noise_rms_px=float(np.sqrt(np.mean(np.sum(err**2,axis=1)))),verdict=v,outcome='correct' if v==branch else 'wrong' if v in ('A','B') else v,tests=len(oo[m])))
 return out
def null(i):
 r=profiles[i];q=correction(r,r['q'],calm[fold.get(i,i%5)]);s=dict(r);s['gs']=[r['h']@BEQ.T/cal,(r['h']@T.T)@BEQ.T/cal];s['rb']=s['ra']@UEQ.T
 old=ev.U;ev.U=UEQ
 try:z=compare(s,q,2000,METHODS)
 finally:ev.U=old
 return [dict(frame=i,method=m,status='null' if z else 'not_evaluable',delta=float(z[m]['delta']) if z else '') for m in METHODS]
if __name__=='__main__':
 t=time.time();out=[];nn=[]
 print('templates',templates,flush=True)
 with ProcessPoolExecutor(max_workers=7) as ex:
  fu={ex.submit(null,i):'null' for i in eligible};fu.update({ex.submit(synthetic,i):'synthetic' for i in templates});cnt=0
  for f in as_completed(fu):
   v=f.result();(nn if fu[f]=='null' else out).extend(v);cnt+=1
   if cnt%25==0 or cnt==len(fu):print('controls',cnt,'/',len(fu),'seconds',round(time.time()-t,1),flush=True)
 write(P/'synthetic_controls.csv',out);write(P/'exact_null.csv',nn)
 print('done',len(out),len(nn),flush=True)

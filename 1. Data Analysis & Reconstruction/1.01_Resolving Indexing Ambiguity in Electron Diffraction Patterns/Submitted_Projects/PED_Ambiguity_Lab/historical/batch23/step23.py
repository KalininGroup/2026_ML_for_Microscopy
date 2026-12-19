"""Hybrid PCA exploration: observed apertures + theoretical electron structure factors.
Run from project root. Read-only original TIFF. No real branch truth, no certified indexing.
"""
import sys,io,zipfile,time,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from PIL import Image
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,'batch22')
import step22 as s
import structure as st
g=s.g;O=Path('batch23');NREP=24
# Reuse validated fractional aperture/background function, no TIFF reader dependency:
src=Path('step18_inputs/13_intensity_integration.py').read_text()
start=src.index('def weights(');end=src.index('def selftest(')
exec(src[start:end])
atoms=st.load(g.B);checks=st.tests(g.B,atoms);print('crystal checks',checks,flush=True)
def measure():
 allrefs=defaultdict(list)
 for (f,j),v in g.rf.items():allrefs[f].append(v)
 rows=[];raw={}
 sha=hashlib.file_digest(open('raw_input/raw.zip','rb'),'sha256').hexdigest()
 assert sha==json.loads(Path('actual_diagnostic/step04/manifest.json').read_text())['raw_sha256']
 with zipfile.ZipFile('raw_input/raw.zip') as z:
  for i,f in enumerate(g.fs,1):
   im=np.array(Image.open(io.BytesIO(z.read(f['frame']))));assert im.shape==(512,512)
   r=g.profiles.get(i)
   rr=allrefs[f['frame']]
   stats={'frame':i,'filename':f['frame'],'raw_verified':1,'accepted_spots':len(rr),'paired_spots':0,'aperture_pass':0}
   if r is not None:
    beam=np.array([float(f['center_x_px']),float(f['center_y_px'])])
    xy=np.array([[float(v['x_refined_px']),float(v['y_refined_px'])] for v in rr])
    radius=float(np.clip(1.25*np.median([np.sqrt(float(v['fwhm_x_px'])*float(v['fwhm_y_px'])) for v in rr]),3,6))
    result=[]
    for j,h in zip(r['ids'],r['h']):
     v=g.rf[f['frame'],j];p=np.array([float(v['x_refined_px']),float(v['y_refined_px'])]);neighbors=xy[np.linalg.norm(xy-p,axis=1)>.75]
     q=integrate(im,p,neighbors,beam,radius);model=float(v['intensity_model_counts'])
     result.append((q,model));rows.append(dict(frame=i,spot_id=j,h=int(h[0]),k=int(h[1]),l=int(h[2]),radius=radius,model=model,**q))
    stats.update(paired_spots=len(result),aperture_pass=sum(v['usable'] and model>0 for v,model in result));raw[i]=result
   yield stats
   if i%150==0:print('TIFF decoded',i,flush=True)
 pd.DataFrame(rows).to_csv(O/'measured_intensities.csv',index=False)
 global M;M=raw
def intensity_predictions(r,keep):
 h=r['h'][keep];ht=h@g.T.T
 I=np.stack([st.factors(h,g.B,atoms),st.factors(ht,g.B,atoms)])
 J=np.stack([st.factors(h,g.B,atoms,False),st.factors(ht,g.B,atoms,False)])
 q=np.linalg.norm((h@g.B.T+ht@g.B.T)/2,axis=1) # not a useful norm under a/c transform
 q=(np.linalg.norm(h@g.B.T,axis=1)+np.linalg.norm(ht@g.B.T,axis=1))/2
 orbit=[r['orbits'][j] for j in np.flatnonzero(keep)]
 groups=sorted(set(orbit));idx=np.array([groups.index(v) for v in orbit]);masks=[idx%3==k for k in range(3)]
 if any(te.sum()<2 or (~te).sum()<4 for te in masks):return
 return I,J,q,idx,masks
def logtpl(I,floor=.03):
 med=np.median(I[I>1e-12]) if np.any(I>1e-12) else 1
 return np.log(I+floor*med)
def ifeature(Y,I,q,masks,floor=.03):
 Y=np.atleast_2d(Y);N,n=Y.shape;L=logtpl(I,floor)
 # same nuisance design for A and B: log scale and smooth radial intensity trend
 q=(q-q.mean())/max(q.std(),1e-6);H=np.c_[np.ones(n),q];E=[]
 for b in range(2):
  R=Y-L[b];e=np.zeros_like(R)
  for te in masks:
   tr=~te;e[:,te]=R[:,te]-(R[:,tr]@np.linalg.pinv(H[tr]).T)@H[te].T
  E.append(e)
 A,B=E;sc=np.maximum(.35**2,(A**2+B**2).mean(axis=1)/2)
 ds=B**2-A**2
 # rank evidence uses detrended log intensity and theoretical logs
 V=np.eye(n)-H@np.linalg.pinv(H);y=Y@V;l=L@V
 rankY=rankdata(y,axis=1);rankL=rankdata(l,axis=1)
 rankY-=rankY.mean(axis=1)[:,None];rankL-=rankL.mean(axis=1)[:,None]
 corr=(rankY@rankL.T)/np.maximum(np.linalg.norm(rankY,axis=1)[:,None]*np.linalg.norm(rankL,axis=1)[None,:],1e-12)
 # difference in normalized squared direct agreement, robust L1, rank correlation
 ix=np.argsort(abs(l[0]-l[1]))[n//2:]
 return np.column_stack([ds.mean(axis=1)/sc,(abs(B).mean(axis=1)-abs(A).mean(axis=1))/np.sqrt(sc),np.median(ds,axis=1)/sc,corr[:,0]-corr[:,1],ds[:,ix].mean(axis=1)/sc,np.sign(ds).mean(axis=1)])
def collect():
 actual=[];controls=[];null=[];details=[]
 for i,r in sorted(g.profiles.items()):
  if i in s.PILOT or i not in M:continue
  keep=np.array([bool(q['usable'] and v>0 and q['large_aperture_counts']>0) for q,v in M[i]])
  if keep.sum()<8:continue
  t=intensity_predictions(r,keep)
  if t is None:continue
  z=s.prep(r)
  if z is None:continue
  y,m,maps,edge,res,rms=z;n=len(y);I,J,q,idx,masks=t;rg=np.random.default_rng(23000+i)
  Y=np.array([[v[0]['intensity_counts'],v[0]['large_aperture_counts'],v[1]] for v,k in zip(M[i],keep) if k]).T
  Y=np.log(Y)
  gv=[y,r['q']]+[y@g.mat(t).T for t in [(.003,0,0),(-.003,0,0),(0,.003,0),(0,-.003,0),(0,0,.002),(0,0,-.002)]]
  G,ea,eb=s.feature(gv,m,maps,edge)
  INT=np.concatenate([ifeature(Y,ref,q,masks,floor) for ref in [I,J] for floor in [.03,.1]])
  a=np.vstack([np.r_[gg,ii] for gg in G for ii in INT]);actual.append((i,a,keep.sum(),len(set(idx)),ea[0],eb[0]))
  null.append(float(np.max(abs(ifeature(Y,np.stack([I[0],I[0]]),q,masks)))))
  for j,h in enumerate(r['h'][keep]):details.append(dict(frame=i,h=int(h[0]),k=int(h[1]),l=int(h[2]),intensity_counts=float(np.exp(Y[0,j])),F2_A=I[0,j],F2_B=I[1,j]))
  # Strongly correlated, synthetic geometry controls; intensity nuisances intentionally imperfect.
  for mode,sig,frac in [('ideal',.35,0),('moderate',1.0,.10),('heavy',2.0,.30)]:
   if mode=='ideal':noise=rg.normal(0,.15,(NREP,n,2));dist=np.zeros((NREP,2,2))
   else:
    signs=rg.choice([-1.,1.],(NREP,len(r['groups'])));ids=[r['groups'].index(v) for v in r['orbits']]
    noise=res[None]*signs[:,ids,None]+rg.normal(0,.35,(NREP,n,2));dist=np.array([g.mat(t)-np.eye(2) for t in rg.uniform(-1,1,(NREP,3))*[.003,.003,.002]])
   # Same noise draws for the two branches; independent orbit and spot errors.
   nn=len(q);rad=(q-q.mean())/max(q.std(),1e-6)
   inoise=sig*(.8*rg.normal(size=(NREP,idx.max()+1))[:,idx]+.6*rg.normal(size=(NREP,nn)))+rg.normal(0,.9,(NREP,1))*rad
   # Unknown intensity transfer represented by changing floor, power compression, outlier mixing.
   base=logtpl(I,.03 if mode!='heavy' else .15)
   w=rg.uniform(.65,1.35,(NREP,1)) if mode!='ideal' else np.ones((NREP,1))
   mask=rg.random((NREP,nn))<frac;perm=np.array([rg.permutation(nn) for _ in range(NREP)])
   for b in (0,1):
    mu=m[b][0];X=s.feature(mu[None]+noise+np.einsum('ni,kji->knj',mu,dist),m,maps,edge)[0]
    true=np.broadcast_to(base[b],(NREP,nn));mixed=np.where(mask,np.take_along_axis(true,perm,axis=1),true)
    simulated=w*mixed+inoise
    V=ifeature(simulated,I,q,masks)
    controls.extend((i,mode,b,v) for v in np.c_[X,V])
 print('eligible',len(actual),'controls',len(controls),flush=True)
 pd.DataFrame(details).to_csv(O/'structure_observations.csv',index=False)
 return actual,controls,null
def evaluate(actual,controls):
 group=np.array([v[0] for v in controls]);mode=np.array([v[1] for v in controls]);truth=np.array([v[2] for v in controls]);X=np.array([v[3] for v in controls]);cols={'Geometry':slice(0,1),'PCA_geometry':slice(0,10),'PCA_intensity':slice(10,16),'PCA_hybrid':slice(0,16),'LDA_hybrid':slice(0,16)}
 pred={k:np.empty(len(X)) for k in cols};real=defaultdict(dict);folds=[]
 for k,(tr,te) in enumerate(GroupKFold(5).split(X,truth,group)):
  tr=tr[mode[tr]=='moderate'];Xt=np.r_[X[tr],-X[tr]];yt=np.r_[truth[tr],1-truth[tr]];test=set(group[te])
  for name,sl in cols.items():
   if name=='Geometry':model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
   elif name=='LDA_hybrid':model=make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
   else:model=make_pipeline(StandardScaler(),PCA(n_components=.95),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
   model.fit(Xt[:,sl],yt);pred[name][te]=s.symprob(model,X[te,sl])
   for i,v,*_ in actual:
    if i in test:real[i][name]=s.symprob(model,v[:,sl])
   if 'pca' in model.named_steps:folds.append(dict(fold=k,model=name,components=int(model.named_steps['pca'].n_components_),variance=float(sum(model.named_steps['pca'].explained_variance_ratio_))))
 out=[]
 for name in cols:
  for sc in ['ideal','moderate','heavy']:
   mask=mode==sc;p=pred[name][mask];t=truth[mask];ok=(p>.5)==t;hi=np.maximum(p,1-p)>=.95
   out.append(dict(model=name,scenario=sc,n=int(len(p)),accuracy=float(ok.mean()),auc=float(roc_auc_score(t,p)),high=int(hi.sum()),high_correct=int((hi&ok).sum()),high_wrong=int((hi&~ok).sum())))
 rs=[];lookup={i:(n,groups,a,b) for i,v,n,groups,a,b in actual}
 for i in range(1,665):
  d=dict(frame=i,prior_candidate=int(i in g.candidates),status='not_evaluable')
  if i in lookup:
   n,groups,a,b=lookup[i];d.update(status='conditional',intensity_spots=int(n),orbits=int(groups),geometry_rms_A=a,geometry_rms_B=b)
   for name,p in real[i].items():
    d.update({name+'_pB':p[0],name+'_min':min(p),name+'_max':max(p),name+'_stable95':'B' if min(p)>=.95 else 'A' if max(p)<=.05 else 'unresolved'})
  rs.append(d)
 df=pd.DataFrame(rs);df.to_csv(O/'frame_results.csv',index=False)
 pd.DataFrame({'frame':group,'scenario':mode,'truth':truth,**pred}).to_csv(O/'synthetic_predictions.csv',index=False)
 return df,out,folds
def main():
 t=time.time();audit=pd.DataFrame(list(measure()));audit.to_csv(O/'raw_audit.csv',index=False)
 print('raw audit',len(audit),'aperture pass',sum(audit.aperture_pass),flush=True)
 actual,controls,null=collect();df,metrics,folds=evaluate(actual,controls)
 out={'TIFF':len(audit),'paired_profiles':int((audit.paired_spots>0).sum()),'measured_pairs':int(sum(audit.paired_spots)),'passed_intensity':int(sum(audit.aperture_pass)),'hybrid_evaluable':len(actual),'prior_candidates_evaluable':int(((df.status=='conditional')&(df.prior_candidate==1)).sum()),'checks':checks,'exact_null_max_intensity_feature':float(max(null)),'synthetic_metrics':metrics,'folds':folds,'conditional_stable95':{k:df.loc[df[k+'_stable95'].isin(['A','B']),['frame',k+'_stable95']].values.tolist() for k in ['Geometry','PCA_geometry','PCA_intensity','PCA_hybrid','LDA_hybrid']},'new_certified':0,'warning':'Kinematical neutral-atom electron factors; simulated log-intensity deviations are approximations, not dynamical PED or independent experimental truth. Probabilities are model scores. No HKL promoted.'}
 (O/'summary.json').write_text(json.dumps(out,indent=2))
 fig,ax=plt.subplots(1,3,figsize=(15,4.5),layout='constrained');met=pd.DataFrame(metrics);names=['Geometry','PCA_geometry','PCA_intensity','PCA_hybrid','LDA_hybrid'];x=np.arange(len(names))
 for j,sc in enumerate(['ideal','moderate','heavy']):
  ax[0].bar(x+(j-1)*.24,met[met.scenario==sc].set_index('model').loc[names].accuracy*100,.24,label=sc)
 ax[0].set(xticks=x,xticklabels=['Geom.','PCA G','PCA I','PCA G+I','LDA G+I'],ylim=(0,100),ylabel='Accuracy simulada (%)',title='Control con verdad conocida');ax[0].axhline(50,linestyle=':',color='gray');ax[0].legend()
 q=df[df.status=='conditional'];ax[1].scatter(q.PCA_geometry_pB,q.PCA_hybrid_pB,s=17,alpha=.7);ax[1].plot([0,1],[0,1],':',color='gray');ax[1].axhline(.05,color='orange',ls='--');ax[1].axhline(.95,color='orange',ls='--');ax[1].set(xlim=(0,1),ylim=(0,1),xlabel='PCA geometría: score B',ylabel='PCA híbrido: score B',title=f'{len(q)} patrones experimentales')
 d=pd.read_csv(O/'structure_observations.csv');ax[2].scatter(np.log10(d.F2_A+1e-4),np.log10(d.F2_B+1e-4),s=8,alpha=.3);ax[2].set(xlabel='log10 |F_A|²',ylabel='log10 |F_B|²',title='Contraste estructural calculado');ax[2].axline((0,0),slope=1,color='gray',ls=':')
 fig.suptitle('Step 23 | Aspirina · PCA híbrido de geometría e intensidad');fig.savefig(O/'Step23_Hybrid_PCA.png',dpi=170);plt.close(fig)
 print(json.dumps(out,indent=2),flush=True);print('seconds',time.time()-t,flush=True)
if __name__=='__main__':main()

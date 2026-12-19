"""Exploratory Step22, conditional geometry learning; run from project scratch root.
Dependencies: numpy scipy pandas scikit-learn matplotlib pillow; prior Step21 inputs.
No experimental truth labels. Simulations are local projected CIF templates, not dynamical PED.
"""
import sys, os, io, json, zipfile, hashlib, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,'batch21')
import graph_eval as g
O=Path('batch22'); rng=np.random.default_rng(22407)
PILOT={53,99}
NREP=24
FEATURES=['SSE_standardized','radial_SSE','tangential_SSE','pair_distance_SSE','median_spot_SSE','trimmed_spot_SSE','mean_absolute_error','fraction_A_better','outer_spot_SSE','inner_spot_SSE']
def raw_pca():
    rows=[]
    spots=defaultdict(list)
    for (f,j),s in g.rf.items(): spots[f].append(s)
    with zipfile.ZipFile('raw_input/raw.zip') as z:
        for i,f in enumerate(g.fs,1):
            a=np.array(Image.open(io.BytesIO(z.read(f['frame']))),float)
            assert a.shape==(512,512)
            # Rotation-invariant radial annuli, pixel count quantiles, measured spot features.
            yy,xx=np.ogrid[:512,:512]
            r=np.hypot(xx-float(f['center_x_px']), yy-float(f['center_y_px']))
            log=np.log1p(np.maximum(a,0))
            rr=spots[f['frame']]
            d=np.array([[float(s['x_refined_px'])-float(f['center_x_px']),float(s['y_refined_px'])-float(f['center_y_px'])] for s in rr]).reshape(-1,2)
            rad=np.linalg.norm(d,axis=1)
            row={'frame':i,'spot_count':len(rr)}
            for p in [25,50,75,90,95,99,99.9]: row['log_pixel_q'+str(p)]=np.percentile(log,p)
            for lo,hi in zip([12,40,80,120,160,200],[40,80,120,160,200,250]):
                v=log[(r>=lo)&(r<hi)]
                row[f'annulus_{lo}_{hi}_mean']=float(v.mean()) if len(v) else 0
                row[f'annulus_{lo}_{hi}_q95']=float(np.percentile(v,95)) if len(v) else 0
            for p in [25,50,75,90]: row['spot_radius_q'+str(p)]=float(np.percentile(rad,p)) if len(rad) else 0
            row['median_log_snr']=float(np.median([np.log1p(max(0,float(s['snr']))) for s in rr])) if rr else 0
            row['median_sigma']=float(np.median([float(s['sigma_position_px']) for s in rr])) if rr else 0
            rows.append(row)
            if i%200==0: print('TIFF',i,flush=True)
    df=pd.DataFrame(rows); columns=list(df.columns[1:])
    X=df[columns].replace([np.inf,-np.inf],np.nan).fillna(0)
    sc=StandardScaler();p=PCA().fit(sc.fit_transform(X));u=p.transform(sc.transform(X))
    df['PC1']=u[:,0];df['PC2']=u[:,1];df.to_csv(O/'tiff_pca.csv',index=False)
    pd.DataFrame(p.components_,columns=columns).to_csv(O/'tiff_pca_loadings.csv',index=False)
    return df,p.explained_variance_ratio_
def prep(r):
    i=r['frame'];y=g.correction(r,r['q'],g.calm[g.fold.get(i,i%5)])
    pp=g.pair(r,y,robust=True,double=True)
    n=len(y);m=[]
    for b in range(2):
        R,o,_,e,lab=pp[b]
        mu=lab[:,:2]+o
        J=np.concatenate([g.rot_jac(lab),np.broadcast_to(np.eye(2),(n,2,2))],axis=-1).reshape(n*2,5)
        m.append((mu,J))
    # One grouped, held-out partition. Linearized least squares on other orbits.
    masks=g.partition(r,22420)
    if any(np.sum(~te)<6 or np.sum(te)<2 for te in masks): return None
    # residual map on held-out coordinates, one map per branch.
    maps=[]
    for mu,J in m:
        M=np.zeros((2*n,2*n))
        w=r['weights'].ravel()
        for te in masks:
            tr=np.repeat(~te,2);tt=~tr
            M[np.ix_(tt,tt)]=np.eye(tt.sum())
            M[np.ix_(tt,tr)]=-J[tt]@np.linalg.pinv(J[tr]/w[tr,None],rcond=1e-7)/w[tr]
        maps.append(M)
    pairs=[]
    for te in masks:
        j=np.flatnonzero(te);a,b=np.triu_indices(len(j),1);pairs.extend(zip(j[a],j[b]))
    a,b=np.array(pairs).T
    H=np.c_[np.ones(n),r['h']]
    affine_res=y-H@np.linalg.lstsq(H,y,rcond=None)[0]
    rms=min(np.sqrt(np.mean(np.sum((y-mu)**2,axis=1))) for mu,J in m)
    rr=np.sqrt(np.mean(np.sum(affine_res**2,axis=1)))
    # Approximate, branch-neutral noise scale from fitted residuals.
    res=affine_res*min(3,max(.5,rms/max(rr,.05)))
    return y,m,maps,(a,b),res,rms
def feature(Z,m,maps,edge):
    Z=np.asarray(Z);N,n,_=Z.shape
    residual=[]; radial=[]; tangent=[]; pairerr=[]; pred=[]
    for (mu,J),M in zip(m,maps):
        e=((Z-mu).reshape(N,2*n)@M.T).reshape(N,n,2)
        p=Z-e;pred.append(p)
        v=mu-mu.mean(axis=0);u=v/np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-9)
        rad=(e*u).sum(axis=2);radial.append(rad**2);tangent.append((e[:,:,0]*(-u[:,1])+e[:,:,1]*u[:,0])**2)
        residual.append((e**2).sum(axis=2))
        a,b=edge
        pairerr.append((np.linalg.norm(Z[:,a]-Z[:,b],axis=2)-np.linalg.norm(p[:,a]-p[:,b],axis=2))**2)
    A,B=residual;scale=np.maximum(.35**2,(A+B).mean(axis=1)/4)
    d=B-A
    signed=lambda V:(V[1].mean(axis=1)-V[0].mean(axis=1))/scale
    def trimmed(v): 
        s=np.sort(v,axis=1);k=max(1,int(.85*n));return s[:,:k].mean(axis=1)
    r=np.linalg.norm((m[0][0]+m[1][0])/2,axis=1);outer=r>=np.median(r)
    inner=~outer
    if not inner.any():inner=outer
    X=np.column_stack([d.mean(axis=1)/scale,signed(radial),signed(tangent),signed(pairerr),(np.median(B,axis=1)-np.median(A,axis=1))/scale,(trimmed(B)-trimmed(A))/scale,(np.sqrt(B).mean(axis=1)-np.sqrt(A).mean(axis=1))/np.sqrt(scale),(np.sign(d)).mean(axis=1),d[:,outer].mean(axis=1)/scale,d[:,inner].mean(axis=1)/scale])
    return X,np.sqrt(A.mean(axis=1)),np.sqrt(B.mean(axis=1))
def collect():
    actual=[];controls=[];null=[]
    for i,r in sorted(g.profiles.items()):
        if i in PILOT: continue
        q=prep(r)
        if q is None:continue
        y,m,maps,edge,res,rms=q;n=len(y)
        rg=np.random.default_rng(22400+i)
        # real + nominal + calibration stress alternatives
        variants=[y,r['q']]
        for a,b,c in [(.003,0,0),(-.003,0,0),(0,.003,0),(0,-.003,0),(0,0,.002),(0,0,-.002)]:
            variants.append(y@g.mat([a,b,c]).T)
        x,ea,eb=feature(variants,m,maps,edge)
        actual.append((i,x,ea,eb,n,rms,float(np.sqrt(np.mean(np.sum((m[0][0]-m[1][0])**2,axis=1))))))
        # simulated truth under each fitted CIF branch. Independent draw conditional on template.
        for mode in ['ideal','stress']:
            if mode=='ideal':
                noise=rg.normal(0,.15,(NREP,n,2));dist=np.zeros((NREP,2,2))
            else:
                # signs held by pseudo-orbit, plus centroid floor and common affine calibration error
                signs=rg.choice([-1.,1.],(NREP,len(r['groups'])))
                ids=[r['groups'].index(t) for t in r['orbits']]
                noise=res[None]*signs[:,ids,None]+rg.normal(0,.35,(NREP,n,2))
                dist=np.array([g.mat(t)-np.eye(2) for t in rg.uniform(-1,1,(NREP,3))*[.003,.003,.002]])
            for branch in (0,1):
                mu=m[branch][0];z=mu[None]+noise+np.einsum('ni,kji->knj',mu,dist)
                X,_,_=feature(z,m,maps,edge)
                controls.extend((i,mode,branch,v) for v in X)
        # exact symmetry control by construction; identical predictions and residual map.
        X,_,_=feature(y[None],[m[0],m[0]],[maps[0],maps[0]],edge);null.append(float(np.max(np.abs(X))))
    return actual,controls,null
def symprob(model,X):
    return (model.predict_proba(X)[:,1]+1-model.predict_proba(-X)[:,1])/2
def evaluate(actual,controls):
    group=np.array([t[0] for t in controls]);mode=np.array([t[1] for t in controls]);truth=np.array([t[2] for t in controls]);X=np.array([t[3] for t in controls])
    # Feature signs positive favor A (0); symmetrize training by exchanging branch names.
    modelnames=['Geometry','LDA','PCA_LDA']
    pred={k:np.full(len(X),np.nan) for k in modelnames}
    real={i:{} for i,*_ in actual};folds=[]
    for k,(tr,te) in enumerate(GroupKFold(5).split(X,truth,group)):
        tr=tr[mode[tr]=='stress'] # empirical stress controls only for training
        Xt=np.vstack([X[tr],-X[tr]]);yt=np.r_[truth[tr],1-truth[tr]]
        models={'Geometry':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)),
                'LDA':make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')),
                'PCA_LDA':make_pipeline(StandardScaler(),PCA(n_components=.95),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))}
        for name,model in models.items():
            sl=slice(0,1) if name=='Geometry' else slice(None)
            model.fit(Xt[:,sl],yt)
            pred[name][te]=symprob(model,X[te,sl])
            for i,v,*_ in actual:
                if i in set(group[te]):real[i][name]=symprob(model,v[:,sl])
        folds.append({'fold':k,'train_frames':len(set(group[tr])),'test_frames':len(set(group[te])),'PCA_components':int(models['PCA_LDA'].named_steps['pca'].n_components_),'PCA_variance':float(models['PCA_LDA'].named_steps['pca'].explained_variance_ratio_.sum())})
    metrics=[]
    for name in modelnames:
        for sc in ('ideal','stress'):
            mask=mode==sc;p=pred[name][mask];t=truth[mask];hat=(p>.5).astype(int);conf=np.maximum(p,1-p);high=conf>=.95
            metrics.append(dict(model=name,scenario=sc,n=int(len(p)),frames=int(len(set(group[mask]))),accuracy=float(accuracy_score(t,hat)),auc=float(roc_auc_score(t,p)),brier=float(brier_score_loss(t,p)),high=int(high.sum()),high_correct=int(np.sum(high&(hat==t))),high_wrong=int(np.sum(high&(hat!=t)))))
    pd.DataFrame(dict(frame=group,scenario=mode,truth=truth,**{name:pred[name] for name in modelnames})).to_csv(O/'synthetic_predictions.csv',index=False)
    rows=[]
    ar={i:(v,ea,eb,n,rms,gap) for i,v,ea,eb,n,rms,gap in actual}
    for i in range(1,665):
        row={'frame':i,'candidate':int(i in g.candidates),'pilot':int(i in PILOT),'status':'not_evaluable'}
        if i in real:
            v,ea,eb,n,rms,gap=ar[i];row.update(status='conditional',n=n,rms_A=ea[0],rms_B=eb[0],template_gap_px=gap)
            for name in modelnames:
                p=real[i][name]
                label='A' if np.max(p)<=.05 else 'B' if np.min(p)>=.95 else 'unresolved'
                row.update({name+'_pB':p[0],name+'_pB_min':min(p),name+'_pB_max':max(p),name+'_stable95':label})
        rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(O/'frame_results.csv',index=False)
    return df,metrics,folds
def main():
    t=time.time();df,ev=raw_pca();print('Raw PCA done',len(df),ev[:3],flush=True)
    actual,controls,null=collect();print('conditional',len(actual),'controls',len(controls),flush=True)
    fr,metrics,folds=evaluate(actual,controls)
    out={'TIFF':len(df),'raw_PCA_variance_first_3':ev[:3].tolist(),'conditional_evaluable':len(actual),'candidate_evaluable':int(((fr.candidate==1)&(fr.status=='conditional')).sum()),'pilot_excluded':sorted(PILOT),'synthetic_metrics':metrics,'folds':folds,'exact_null_max_feature':max(null),'stable95':{k:fr.loc[fr[k+'_stable95'].isin(['A','B']),['frame',k+'_stable95']].values.tolist() for k in ['Geometry','LDA','PCA_LDA']},'new_certified':0,'warning':'Conditional simulations from locally fitted CIF geometry; not experimental labels or a real ASTAR benchmark. High probabilities are synthetic-model scores, not validated experimental confidence. Linearized refits; no dynamical intensities used in the classifier.'}
    (O/'summary.json').write_text(json.dumps(out,indent=2))
    fig,ax=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
    ax[0].scatter(df.PC1,df.PC2,c=df.spot_count,cmap='viridis',s=13,alpha=.8);ax[0].set(title='664 original TIFF: PCA exploratorio',xlabel=f'PC1 ({ev[0]:.1%})',ylabel=f'PC2 ({ev[1]:.1%})')
    m=pd.DataFrame(metrics);names=['Geometry','LDA','PCA_LDA'];x=np.arange(3)
    for j,sc in enumerate(['ideal','stress']):
        y=m[m.scenario==sc].set_index('model').loc[names].accuracy*100;ax[1].bar(x+(j-.5)*.35,y,.35,label=sc)
    ax[1].axhline(50,color='gray',linestyle=':');ax[1].set(xticks=x,xticklabels=['Geometry','LDA','PCA+LDA'],ylim=(0,100),ylabel='Accuracy simulada (%)',title='Control con verdad conocida');ax[1].legend()
    q=fr[fr.status=='conditional'];ax[2].scatter(q.Geometry_pB,q.PCA_LDA_pB,s=17,alpha=.65);ax[2].plot([0,1],[0,1],':',color='gray');ax[2].axhline(.05,color='orange',linestyle='--');ax[2].axhline(.95,color='orange',linestyle='--');ax[2].set(xlim=(0,1),ylim=(0,1),xlabel='Modelo geométrico: puntuación B',ylabel='PCA+LDA: puntuación B',title=f'{len(q)} patrones: sin verdad experimental')
    fig.suptitle('Step 22 | Aspirina · PCA y ambigüedad a/c',fontsize=16);fig.savefig(O/'Step22_PCA.png',dpi=170);plt.close(fig)
    print(json.dumps(out,indent=2));print('seconds',time.time()-t,flush=True)
if __name__=='__main__':main()

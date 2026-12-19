import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':18})
out={}
for name,f,stk in [('fine','dl_polymer_height.npz',None),('broad','dl_polymer_broad.npz','fire_log_stiffness')]:
    d=np.load(f); X=d['X']; S=X[:4].sum(0); se=X[4]
    if name=='fine':
        P=np.load('poly_maps.npz'); # fine soft map lives on BSD 1000 grid; dl_polymer_height is a crop of it -> rebuild crop via correlation of S
        ST=P['STIFF']; va=P['va']; Sfull=P['S']
        import cv2; m=cv2.matchTemplate(Sfull.astype(np.float32),S.astype(np.float32),cv2.TM_CCOEFF_NORMED); _,c,_,loc=cv2.minMaxLoc(m)
        st=ST[loc[1]:loc[1]+S.shape[0],loc[0]:loc[0]+S.shape[1]]; vv=va[loc[1]:loc[1]+S.shape[0],loc[0]:loc[0]+S.shape[1]]; print('fine crop match',round(c,3),loc,vv.mean())
        st=np.log(np.clip(st,1,None)) if st.max()>100 else st
    else:
        st=d[stk]; vv=d['valid'].astype(bool)
    st=ndi.gaussian_filter(st,2.0)   # FIRE per-pixel noise: smooth before splitting (both areas)
    gm=GaussianMixture(2,random_state=0).fit(st[vv][::3].reshape(-1,1)); o=np.argsort(gm.means_.ravel())
    soft=(gm.predict_proba(st.reshape(-1,1))[:,o][:,0]>0.5).reshape(st.shape)&vv
    z=lambda a:(a-np.median(a[vv]))/(1.4826*np.median(np.abs(a[vv]-np.median(a[vv]))))
    Sz=ndi.gaussian_filter(z(S),1.5); SEz=ndi.gaussian_filter(z(se),1.0)
    # Task 3 detector (same rules as task3.py, pixel 0.04 um)
    dark=ndi.binary_opening(Sz<-2.0,iterations=2); lab,nl=ndi.label(dark); objs=ndi.find_objects(lab); tp=fp=0; cands=[]
    for i,o_ in enumerate(objs):
        mm=lab[o_]==i+1; yy,xx=np.nonzero(mm)
        if len(yy)<20: continue
        ev=np.linalg.eigvalsh(np.cov(np.stack([yy,xx]))); 
        if np.sqrt(ev[1]/max(ev[0],1e-6))>1.6: continue
        bb=tuple(slice(max(s_.start-8,0),s_.stop+8) for s_ in o_)
        if ndi.gaussian_filter(z(S),1.0)[bb].max()>3.0 or np.abs(SEz[bb]).max()>4.5: continue
        hit=soft[o_][mm].mean()>0.3; tp+=hit; fp+=(not hit); cy,cx=ndi.center_of_mass(lab==i+1); cands.append((cy,cx,2*np.sqrt(mm.sum()/np.pi)*0.04,hit))
    # physics prior map: 2-cluster split of BSD darkness
    g=GaussianMixture(2,random_state=0).fit(Sz[vv][::3].reshape(-1,1)); dk=np.argmin(g.means_.ravel()); pdark=(g.predict_proba(Sz.reshape(-1,1))[:,dk].reshape(Sz.shape)>0.5)
    f1=lambda p,t: 2*(p&t).sum()/max(p.sum()+t.sum(),1)
    out[name]=dict(soft_area_pct=round(float(soft[vv].mean()*100),1),detector_candidates=len(cands),detector_precision=round(tp/max(tp+fp,1),2),
                   physics_prior_F1=round(float(f1(pdark&vv,soft)),2),bsd_dark_vs_soft_corr=round(float(np.corrcoef(Sz[vv],soft[vv])[0,1]),2))
    if name=='broad':
        fig,ax=plt.subplots(1,3,figsize=(24,8.4))
        ax[0].imshow(S,cmap='gray',vmin=np.percentile(S,1),vmax=np.percentile(S,99)); ax[0].set_title('New area: BSD (SEM)')
        ax[1].imshow(st,cmap='magma',vmin=np.percentile(st,1),vmax=np.percentile(st,99)); ax[1].contour(soft.astype(float),[0.5],colors='cyan',linewidths=1); ax[1].set_title('FIRE stiffness (cyan = soft)')
        ax[2].imshow(S,cmap='gray',vmin=np.percentile(S,1),vmax=np.percentile(S,99))
        for cy,cx,dd,hit in cands: ax[2].add_patch(plt.Circle((cx,cy),max(dd/0.04/2+6,10),fill=False,ec='lime' if hit else 'red',lw=2.5))
        ax[2].set_title(f'Detector: green = confirmed soft, red = not\nprecision {out[name]["detector_precision"]:.0%} (fine area: 86%)')
        for a in ax: a.axis('off')
        plt.tight_layout(); plt.savefig('broad_soft.png',dpi=70,bbox_inches='tight')
json.dump(out,open('broad_soft.json','w'),indent=1); print(json.dumps(out,indent=1))

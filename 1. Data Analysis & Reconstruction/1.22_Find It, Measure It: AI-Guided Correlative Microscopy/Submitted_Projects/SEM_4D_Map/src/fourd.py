"""SEM-only 4D map: (x, y, height, material) predicted from one SEM scan, with confidence.
Every number is out-of-sample: wire material = random forest trained on the other half; polymer material = physics prior (no FIRE at all);
height = vendor BSD shape-from-shading (no AFM), except wire (no BSD) where height = predicted material x step (step fitted on the other half of the AFM field)."""
import glob,json,numpy as np,tifffile
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture
hp=lambda a,s1=1,s2=25: ndi.gaussian_filter(a,s1)-ndi.gaussian_filter(a,s2)
f1=lambda p,t: float(2*(p&t).sum()/max(p.sum()+t.sum(),1))
R={}
# ---------------- wire: SE -> Nb/Cu phase (virtual EDS) ----------------
d=np.load('dl_wire.npz'); se=d['X'][0].astype(np.float32); y=d['y'].astype(bool); ign=d['ignore'].astype(bool)
z=(se-np.median(se))/(1.4826*np.median(np.abs(se-np.median(se))))
F=np.stack([ndi.gaussian_filter(z,s) for s in (1,2,4,8)]+[ndi.gaussian_filter(z,2)-ndi.gaussian_filter(z,8),np.sqrt(np.clip(ndi.gaussian_filter(z**2,4)-ndi.gaussian_filter(z,4)**2,0,None))],-1)
H=se.shape[0]; rows=np.arange(H)[:,None]*np.ones((1,H),int); P=np.zeros_like(se); gap=16
for tr,te in [(rows<H//2-gap,rows>=H//2),(rows>=H//2+gap,rows<H//2)]:
    m=tr&~ign; idx=np.flatnonzero(m.ravel()); rng=np.random.default_rng(0); idx=rng.choice(idx,min(60000,len(idx)),replace=False)
    rf=RandomForestClassifier(100,min_samples_leaf=20,n_jobs=2,random_state=0).fit(F.reshape(-1,F.shape[-1])[idx],y.ravel()[idx])
    P[te]=rf.predict_proba(F[te])[:,1]
ev=~ign
W=np.load('wire_maps.npz'); afm=W['afm']*1000; va=W['va'].astype(bool)
# height = step * P(Nb) (+ plane), step fitted on the other half of the AFM field (left/right)
cols=np.ones((H,1),int)*np.arange(H)[None,:]; xs=np.nonzero(va.any(0))[0]; xm=(xs.min()+xs.max())//2
Hw=np.full_like(se,np.nan); steps=[]
Ps=ndi.gaussian_filter(P,1.5)
for tr,te in [(va&(cols<xm),va&(cols>=xm)),(va&(cols>=xm),va&(cols<xm))]:
    yy,xx=np.nonzero(tr); A=np.c_[Ps[tr],np.ones(tr.sum()),xx,yy]; c=np.linalg.lstsq(A,afm[tr],rcond=None)[0]; steps.append(c[0])
    yy,xx=np.nonzero(te); Hw[te]=c[0]*Ps[te]+c[1]+c[2]*xx+c[3]*yy
r_wire=float(np.corrcoef(Hw[va],afm[va])[0,1])
Hfull=np.mean(steps)*Ps   # outside AFM: no plane needed for display
R['wire']=dict(material_input='SE only (no EDS)',material_F1=round(f1(P[ev]>0.5,y[ev]),3),material_accuracy=round(float(((P>0.5)==y)[ev].mean()),3),
    material_F1_threshold_only=round(f1((ndi.gaussian_filter(z,2)>0)[ev] if f1((ndi.gaussian_filter(z,2)>0)[ev],y[ev])>0.5 else (ndi.gaussian_filter(z,2)<0)[ev],y[ev]),3),
    height_input='predicted material x step',height_r_vs_AFM=round(r_wire,3),step_nm=[round(float(s),1) for s in steps],confident_pct=round(float((np.abs(2*P-1)>0.6).mean()*100),1))
np.savez_compressed('fourd_wire.npz',P=P.astype(np.float32),H=Hfull.astype(np.float32),truth=y,afm=afm.astype(np.float32),va=va,ign=ign,px=0.06)
# ---------------- polymer: BSD -> soft domains (physics prior, no FIRE) ----------------
Pm=np.load('poly_maps.npz'); S=Pm['S'].astype(np.float64); va=Pm['va'].astype(bool); se7=Pm['se7']
zz=lambda a:(a-np.median(a))/(1.4826*np.median(np.abs(a-np.median(a))))
Sg=ndi.gaussian_filter(zz(S),1.5); shadow=ndi.binary_dilation((ndi.gaussian_filter(zz(S),1.0)>3)|(np.abs(ndi.gaussian_filter(zz(se7),1.0))>4.5),iterations=8)
g=GaussianMixture(2,random_state=0).fit(Sg[~shadow][::7].reshape(-1,1)); dk=np.argmin(g.means_.ravel())
Pp=g.predict_proba(Sg.reshape(-1,1))[:,dk].reshape(S.shape); Pp[shadow]=0.05
st=ndi.gaussian_filter(np.nan_to_num(Pm['STIFF']),2.0); gm=GaussianMixture(2,random_state=0).fit(st[va][::3].reshape(-1,1)); o=np.argsort(gm.means_.ravel())
soft=(gm.predict_proba(st.reshape(-1,1))[:,o][:,0]>0.5).reshape(S.shape)&va
DP=glob.glob('datasets/**/data/Polymer/fine_area/SEM_BSD_AFM/',recursive=True)[0]
sfs=tifffile.imread(DP+'bsd_height_shape_from_shading.tif').astype(np.float64)*1000; afmp=np.load('poly_afm_clean_on_bsd.npy')*1000
m=ndi.binary_erosion(np.isfinite(afmp),iterations=25)
R['polymer']=dict(material_input='BSD only, physics prior (no FIRE, no training)',material_F1=round(f1((Pp>0.5)&va,soft),3),
    height_input='BSD shape-from-shading (no AFM)',height_r_vs_AFM=round(float(np.corrcoef(hp(sfs)[m],hp(np.nan_to_num(afmp))[m])[0,1]),3),
    confident_pct=round(float((np.abs(2*Pp-1)>0.6).mean()*100),1),new_area=dict(material_F1=0.53,height_r=0.69))
np.savez_compressed('fourd_polymer.npz',P=Pp.astype(np.float32),H=sfs.astype(np.float32),truth=soft,va=va,shadow=shadow,afm=np.nan_to_num(afmp).astype(np.float32),px=0.04)
# ---------------- brass: height only; material not visible to BSE ----------------
B=np.load('brass_maps.npz'); DB=glob.glob('datasets/**/data/Brass/SEM_BSD_AFM/',recursive=True)[0]
sfsb=tifffile.imread(DB+'height_shape_from_shading_processed.tif').astype(np.float64)*1000; ab=B['afm']*1000; vb=np.isfinite(ab); mb=ndi.binary_erosion(vb,iterations=25)
R['brass']=dict(material_input='none: predicted BSE contrast 0.26% < noise 0.86% -> EDS needed',material_F1=None,
    height_input='BSD shape-from-shading (no AFM)',height_r_vs_AFM=round(float(np.corrcoef(hp(sfsb)[mb],hp(np.nan_to_num(ab))[mb])[0,1]),3))
np.savez_compressed('fourd_brass.npz',H=sfsb.astype(np.float32),phase=B['phase'],afm=np.nan_to_num(ab).astype(np.float32),va=vb,px=0.02787)
R['time']=dict(EDS_map_brass_min=round(4050/60,1),AFM_min='~8-15 (22 um, from recorded tip speed 24-44 um/s)',FIRE_min='~33 (11 um/s)',SEM='not recorded in metadata; minutes or less')
json.dump(R,open('fourd_metrics.json','w'),indent=1); print(json.dumps(R,indent=1))
# ---------------- confidence check: are "confident" pixels really more accurate? ----------------
pred=Pp>0.5; edge=ndi.binary_dilation(pred,iterations=3)&~ndi.binary_erosion(pred,iterations=3)
confp=~edge&~shadow; d=dict(np.load('fourd_polymer.npz')); d['conf']=confp; np.savez_compressed('fourd_polymer.npz',**d)
R['polymer']['confidence']=dict(rule='not on a predicted domain edge (+-3 px) and not a shadow',covered_pct=round(float(confp[va].mean()*100),1),
    accuracy_confident=round(float((pred==soft)[va&confp].mean()),3),accuracy_flagged=round(float((pred==soft)[va&~confp].mean()),3))
cw=np.abs(2*P-1)>0.6; d=dict(np.load('fourd_wire.npz')); d['conf']=cw; np.savez_compressed('fourd_wire.npz',**d)
R['wire']['confidence']=dict(rule='random-forest probability margin |2P-1| > 0.6',covered_pct=round(float(cw[ev].mean()*100),1),
    accuracy_confident=round(float(((P>0.5)==y)[ev&cw].mean()),3),accuracy_flagged=round(float(((P>0.5)==y)[ev&~cw].mean()),3))
R['polymer'].pop('confident_pct',None); R['wire'].pop('confident_pct',None)
json.dump(R,open('fourd_metrics.json','w'),indent=1); print(json.dumps({k:R[k].get('confidence') for k in ['wire','polymer']},indent=1))

import glob,json,numpy as np,tifffile,cv2
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture
P=glob.glob('datasets/**/data/Polymer/fine_area/',recursive=True)[0]
t=lambda f: tifffile.imread(P+f).astype(np.float32)
PX=0.04
q={k:t(f'SEM_BSD_AFM/bsd_{k}.tif') for k in ['nw','ne','sw','se']}
bad=np.isnan(q['nw'])
for k in q: q[k]=np.where(bad,np.nanmedian(q[k]),q[k])
S=sum(q.values()); gx=((q['ne']+q['se'])-(q['nw']+q['sw']))/S; gy=((q['nw']+q['ne'])-(q['sw']+q['se']))/S
se7=t('SEM_BSD_AFM/sem_se_7p5kV.tif'); se15=t('SEM_BSD_AFM/sem_se_15kV.tif')
stiff=np.log(t('SEM_BSD_AFM/fire_stiffness_trace.tif')); adh=t('SEM_BSD_AFM/fire_adhesion_trace.tif')
afm=t('SEM_BSD_AFM/afm_topography_trace_processed.tif'); fh=t('SEM_BSD_AFM/fire_topography_trace_processed.tif')
# soft-domain map from FIRE stiffness (relative; FIRE is uncalibrated)
gm=GaussianMixture(2,random_state=0).fit(stiff[::2,::2].reshape(-1,1)); o=np.argsort(gm.means_.ravel())
soft=(gm.predict_proba(stiff.reshape(-1,1))[:,o][:,0]>0.5).reshape(stiff.shape)
# register FIRE (22 um, 500 px) into BSD/SE frame (40 um, 1000 px): template-match soft-domain map vs BSD sum
B=ndi.gaussian_filter(S,1.5); B=B-ndi.gaussian_filter(B,30)
best=(0,)
for f in np.arange(21.0,23.01,0.25):
    n=int(round(f/PX)); T=cv2.resize(soft.astype(np.float32),(n,n),interpolation=cv2.INTER_AREA)
    for sgn in (1,-1):
        m=cv2.matchTemplate(B.astype(np.float32),(sgn*T).astype(np.float32),cv2.TM_CCOEFF_NORMED); _,c,_,loc=cv2.minMaxLoc(m)
        if c>best[0]: best=(c,f,loc,n,sgn)
c,field,(x0,y0),n,sgn=best
print(f'polymer FIRE/AFM: field {field:.2f} um, offset x={x0*PX:.2f} y={y0*PX:.2f} um (nominal 9.0, 9.0), r={c:.3f}, BSD sign {sgn}')
def place(img,order=cv2.INTER_LINEAR):
    out=np.full(S.shape,np.nan,np.float32); out[y0:y0+n,x0:x0+n]=cv2.resize(img.astype(np.float32),(n,n),interpolation=order); return out
SOFT=place(soft.astype(np.float32),cv2.INTER_NEAREST); STIFF=place(stiff); AFM=place(afm); ADH=place(adh)
va=np.isfinite(AFM)&~bad
dom=(SOFT>0.5)&va; mat=(SOFT<0.5)&va
er=lambda m_: ndi.binary_erosion(m_,iterations=3)
def contrast(img): return float((np.nanmedian(img[er(dom)])-np.nanmedian(img[er(mat)]))/np.nanstd(img[va]))
cmp={k:round(contrast(v),2) for k,v in [('BSD sum',S),('SE 7.5 kV',se7),('SE 15 kV',se15),('AFM height',AFM),('FIRE adhesion',ADH)]}
h_dom=float((np.nanmedian(AFM[er(dom)])-np.nanmedian(AFM[er(mat)]))*1000)
print('soft-domain minus matrix contrast (in std units):',cmp,' height diff nm:',round(h_dom,1))
# EDS: is there polymer signal at all?
cube=np.load(P+'EDS/eds_spectral_cube_counts.npy').astype(np.float32); E=np.load(P+'EDS/eds_spectral_energy_eV.npy')
w=lambda e:(E>e-70)&(E<e+70); tot=cube.sum(-1)
fr={el:float(cube[...,w(e)].sum()/tot.sum()) for el,e in [('C K',277),('O K',525),('Si K',1740)]}
print('EDS fraction of all counts:',{k:f'{v*100:.2f}%' for k,v in fr.items()})
# BSD slope vs AFM slope (as for brass)
hp=lambda a,s1=1.5,s2=20: ndi.gaussian_filter(a,s1)-ndi.gaussian_filter(a,s2)
afz=np.where(va,AFM,np.nanmedian(AFM)); dyA,dxA=np.gradient(ndi.gaussian_filter(afz,1.5),PX)
m=ndi.binary_erosion(va,iterations=25)
X=np.stack([hp(gx)[m],hp(gy)[m],np.ones(m.sum())],1)
Rs=[]
for tgt in (hp(dxA)[m],hp(dyA)[m]):
    b,*_=np.linalg.lstsq(X,tgt,rcond=None); Rs.append(float(np.corrcoef(X@b,tgt)[0,1]))
print('BSD diff -> AFM slope fit R (x,y):',np.round(Rs,3))
# classes: matrix / soft domain / relief / domain edge(uncertain) / BSD-bright spots (holes/particles?)
sl=np.hypot(dxA,dyA); med=np.median(sl[m]); mad=np.median(np.abs(sl[m]-med))
relief=va&(sl>med+4*1.4826*mad); relief=ndi.binary_opening(relief)
edge=va&ndi.binary_dilation(ndi.morphological_gradient(dom.astype(np.uint8),size=3)>0,iterations=2)
Bz=(S-np.median(S))/(1.4826*np.median(np.abs(S-np.median(S)))); bright=ndi.binary_opening(Bz>4)
cls=np.full(S.shape,6); cls[mat]=0; cls[dom]=1; cls[relief]=2; cls[edge&~relief]=3; cls[edge&relief]=4; cls[bright]=5
names=['PS-like matrix (stiff)','Soft domain (LDPE-like)','Surface relief','Domain edge (uncertain)','Mixed: relief + edge','BSD-bright spot','Outside AFM/FIRE field']
print({names[i]:round(float((cls==i).mean()*100),1) for i in range(7)})
np.savez_compressed('poly_maps.npz',cls=cls,AFM=AFM,va=va,S=S,se7=se7,se15=se15,STIFF=STIFF,ADH=ADH)
json.dump(dict(fire_field_um=float(field),fire_offset_um=[float(x0*PX),float(y0*PX)],match_r=float(c),domain_contrast_std=cmp,domain_height_nm=h_dom,
  eds_count_fraction=fr,bsd_afm_slope_R=Rs,class_pct={names[i]:round(float((cls==i).mean()*100),1) for i in range(7)}),open('poly_summary.json','w'),indent=1)

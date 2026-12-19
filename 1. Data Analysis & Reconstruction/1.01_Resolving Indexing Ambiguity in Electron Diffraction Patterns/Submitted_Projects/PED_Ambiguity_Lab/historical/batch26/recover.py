"""Targeted weak-reflection recovery with symmetric A/B predictions and matched-radius decoys.
No new measured spot is created from a CIF alone; acceptance requires pixel evidence.
"""
import sys,io,zipfile,json,time,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from PIL import Image
from scipy.spatial import cKDTree
sys.path[:0]=['batch24','batch23','batch21']
import dynamical as d
g=d.g;st=d.st;O=Path('batch26');LAM=d.LAM
src=Path('step18_inputs/13_intensity_integration.py').read_text();exec(src[src.index('def weights('):src.index('def selftest(')])
m=pd.read_csv('actual_diagnostic/step19/frame_metric_evidence.csv');C=set(m[m.reason.ne('outside candidate set')].frame)
f=pd.read_csv('batch25/frame_results.csv');E=set(f[f.prior_candidate.eq(1)].frame);R=set(f[f.prior_candidate.eq(1)&f.dynamic_robust_preference.isin(['A','B'])].frame)
TARGET=sorted(C-R);PILOT={53,99};assert len(C-E)==41 and len(E-R)==89
S=pd.read_csv('batch23/structure_observations.csv')
M=pd.read_csv('batch23/measured_intensities.csv')
A=pd.read_csv('actual_diagnostic/step18/expanded_observation_audit.csv')
# Theoretical hkl union, paired by prior pseudo operator.
H,_=d.lattice(1.60);H=H[np.any(H!=0,axis=1)];HB=H@g.T.T
keep=(np.linalg.norm(HB@g.B.T,axis=1)<=1.65)&(np.abs(H[:,0])!=np.abs(H[:,2]))
H=H[keep];HB=H@g.T.T
G=H@g.B.T;GB=HB@g.B.T
FA=st.factors(H,g.B,d.ATOMS);FB=st.factors(HB,g.B,d.ATOMS)
floor=.03*np.median(np.r_[FA[FA>1e-10],FB[FB>1e-10]])
contrast=np.abs(np.log(FA+floor)-np.log(FB+floor))
strength=np.maximum(FA,FB)
def make_profile(i):
 # use same geometry profiles as Step25, or provisional prior common HKL if too few.
 if i in g.profiles:return g.profiles[i]
 f=g.fs[i-1];name=f['frame'];o=g.ori[name];rr=g.step07[name];hh=set();ids=set();h=[];sp=[]
 for s in rr:
  j=s['spot_id'];v=tuple(int(s[k+'_A']) for k in 'hkl')
  if v in hh or j in ids or (name,j) not in g.rf:continue
  hh.add(v);ids.add(j);h.append(v);sp.append(j)
 if len(h)<5:return None
 h=np.array(h);beam=np.array([float(f['center_x_px']),-float(f['center_y_px'])]);xy=np.array([[float(g.rf[name,j]['x_refined_px']),-float(g.rf[name,j]['y_refined_px'])] for j in sp])
 if np.linalg.matrix_rank(h-h.mean(axis=0))<2:return None
 ra=np.array(json.loads(o['orientation_A_crystal_to_lab']));rb=np.array(json.loads(o['orientation_B_crystal_to_lab']))
 sig=np.array([[float(g.rf[name,j]['sigma_x_px']),float(g.rf[name,j]['sigma_y_px'])] for j in sp]);w=np.sqrt(1+(np.nan_to_num(sig,nan=.35)/.35)**2)
 orb=[g.orbit(v) for v in h]
 return dict(frame=i,h=h,gs=[h@g.B.T/g.cal,(h@g.T.T)@g.B.T/g.cal],ra=ra,rb=rb,q=xy-beam,xy=xy,beam=beam,weights=w,ids=sp,orbits=orb,groups=sorted(set(orb)))
def inverse(r,mo,y):
 target=y@np.linalg.inv(g.mat(mo['x'])).T;q=target.copy()
 for _ in range(12):q=target-g.features(q,q+r['beam']-[255.5,-255.5])@np.array(mo['theta'])
 xy=q+r['beam'];return xy*np.array([1,-1])
def theoretical(r):
 mo=g.calm[g.fold.get(r['frame'],r['frame']%5)]
 y=g.correction(r,r['q'],mo);fit=g.pair(r,y,robust=True,double=True)
 a=G@fit[0][0].T;b=GB@fit[1][0].T
 def gate(v):
  rad=np.linalg.norm(v[:,:2],axis=1)
  return abs(v[:,2]+.5*LAM*(v**2).sum(axis=1))<=np.sin(np.deg2rad(1))*rad+.010
 ga,gb=gate(a),gate(b)
 pa=inverse(r,mo,a[:,:2]/g.cal+fit[0][1]);pb=inverse(r,mo,b[:,:2]/g.cal+fit[1][1])
 union=np.r_[pa[ga],pb[gb]]
 p=(pa+pb)/2;dist=np.linalg.norm(pa-pb,axis=1)
 cand=ga&gb&(dist<=2.0)&(contrast>=np.log(3))&(strength>=.1)&np.all((p>=13)&(p<=498),axis=1)
 baseline={tuple(v) for v in r['h']};cand &= np.array([tuple(v) not in baseline for v in H])
 return fit,pa,pb,p,union,cand
def score(im,p,sigma):
 # fixed local plane from annulus, identical nine subpixel trial offsets for target and decoys
 x,y=p;ix=np.arange(int(np.floor(x))-8,int(np.floor(x))+10);iy=np.arange(int(np.floor(y))-8,int(np.floor(y))+10)
 if min(ix)<0 or min(iy)<0 or max(ix)>=im.shape[1] or max(iy)>=im.shape[0]:return -1.,p
 xx,yy=np.meshgrid(ix,iy);X=xx-x;Y=yy-y;D=np.sqrt(X*X+Y*Y);z=im[np.ix_(iy,ix)].astype(float)
 Q=np.stack([np.ones_like(X),X,Y],axis=-1);bg=(D>=5.5)&(D<=8.2);keep=bg.copy()
 for _ in range(3):
  if keep.sum()<25:return -1.,p
  beta=np.linalg.lstsq(Q[keep],z[keep],rcond=None)[0];e=z-Q@beta;med=np.median(e[keep]);noise=max(.5,1.4826*np.median(abs(e[keep]-med)));keep=bg&(abs(e-med)<3.5*noise)
 best=(-np.inf,p)
 for dx in [-1.,0.,1.]:
  for dy in [-1.,0.,1.]:
   rr=(X-dx)**2+(Y-dy)**2;w=np.exp(-rr/(2*sigma*sigma))*(rr<=4.8**2);zz=float(np.sum(e*w)/(noise*np.sqrt(np.sum(w*w))))
   if zz>best[0]:best=(zz,p+np.array([dx,dy]))
 return best
def measure(im,p,pa,pb,sigma,rad,known,beam):
 sn,q=score(im,p,sigma)
 a=integrate(im,q,known,beam,rad) if sn>=6 else {}
 good=bool(sn>=6 and a.get('usable',0) and np.linalg.norm(q-pa)<=2.6 and np.linalg.norm(q-pb)<=2.6)
 return sn,q,a,good
def run():
 t=time.time();sha=hashlib.file_digest(open('raw_input/raw.zip','rb'),'sha256').hexdigest();assert sha==json.loads(Path('actual_diagnostic/step04/manifest.json').read_text())['raw_sha256']
 # synthetic readout check: Gaussian peak detected; background-only no detection.
 yy,xx=np.mgrid[:64,:64];im=20+110*np.exp(-((xx-31.4)**2+(yy-31.2)**2)/(2*1.6**2));assert score(im,np.array([31.4,31.2]),1.6)[0]>6 and score(np.full((64,64),20.),np.array([31.4,31.2]),1.6)[0]<1
 allrefs=defaultdict(list)
 for (name,j),v in g.rf.items():allrefs[name].append(v)
 # Exclude all existing Step18 measured or recovered locations; no duplicate discovery claim.
 oldxy=defaultdict(list)
 for _,v in A.iterrows():oldxy[int(v.frame)].append([v.x_px,v.y_px])
 results=[];frame=[];base=[];profiles={}
 with zipfile.ZipFile('raw_input/raw.zip') as z:
  for i in TARGET:
   f=g.fs[i-1];name=f['frame'];im=np.array(Image.open(io.BytesIO(z.read(name))));r=make_profile(i);group='not_evaluable' if i not in E else 'unresolved'
   info=dict(frame=i,group=group,pilot=int(i in PILOT),raw_read=1,orientation_eligible=0,original_paired=0,baseline_intensity_spots=0,targets=0,decoys=0,accepted_targets=0,accepted_decoys=0)
   if r is None:frame.append(info);continue
   fits,pa,pb,p,union,cand=theoretical(r);profiles[i]=r
   # Conservative seed quality check based on common original spots, not newly sought spots.
   y=g.correction(r,r['q'],g.calm[g.fold.get(i,i%5)])
   rms=[np.sqrt(np.mean(np.sum((y-(r['gs'][b]@fits[b][0].T)[:,:2]-fits[b][1])**2,axis=1))) for b in range(2)]
   info.update(original_paired=len(r['h']),fit_RMS_A=rms[0],fit_RMS_B=rms[1])
   rr=allrefs[name];xy=np.array([[float(v['x_refined_px']),float(v['y_refined_px'])] for v in rr]);known=np.vstack([xy,np.array(oldxy[i]).reshape(-1,2)])
   width=float(np.median([np.sqrt(float(v['fwhm_x_px'])*float(v['fwhm_y_px'])) for v in rr]));rad=float(np.clip(1.25*width,3,6));sigma=float(np.clip(width/2.355,1.1,2.5));beam=r['beam']*np.array([1,-1]);minsep=max(7,2*(rad+1))
   # Baseline intensity data frozen from Step23 if available; otherwise measure previous common spots exactly as Step23.
   prev=S[S.frame==i]
   if len(prev):
    base.extend(prev.to_dict('records'));info['baseline_intensity_spots']=len(prev)
   else:
    hh=r['h'];ia=st.factors(hh,g.B,d.ATOMS);ib=st.factors(hh@g.T.T,g.B,d.ATOMS)
    for j,h,fa,fb in zip(r['ids'],hh,ia,ib):
     v=g.rf[name,j];pos=np.array([float(v['x_refined_px']),float(v['y_refined_px'])]);neighbors=xy[np.linalg.norm(xy-pos,axis=1)>.75];q=integrate(im,pos,neighbors,beam,rad)
     if q['usable'] and q['intensity_counts']>0:
      base.append(dict(frame=i,h=int(h[0]),k=int(h[1]),l=int(h[2]),intensity_counts=q['intensity_counts'],F2_A=fa,F2_B=fb));info['baseline_intensity_spots']+=1
   if max(rms)>2.5:frame.append(info);continue
   info['orientation_eligible']=1
   ktree=cKDTree(known);utree=cKDTree(union) if len(union) else None;idx=np.flatnonzero(cand)
   idx=idx[(ktree.query(p[idx])[0]>=minsep)&(np.linalg.norm(p[idx]-beam,axis=1)>=25)]
   # Symmetric contrast ranking, with predicted strength as a secondary criterion.
   idx=idx[np.argsort(-(np.minimum(contrast[idx],8)*np.log1p(strength[idx])),kind='stable')]
   chosen=[];controls=[];rg=np.random.default_rng(26000+i)
   # No pixel intensity is read for ranking, selecting locations, or decoy design.
   for j in idx:
    if len(chosen)>=28:break
    if any(np.linalg.norm(p[j]-p[k])<minsep for k,_ in chosen):continue
    q=p[j]-beam;radius=np.linalg.norm(q);theta=np.arctan2(q[1],q[0]);dec=[]
    for shift in rg.permutation(np.r_[np.linspace(8.,32.,20),-np.linspace(8.,32.,20)]):
     v=theta+shift/radius;pos=beam+radius*np.array([np.cos(v),np.sin(v)])
     if np.any(pos<13) or np.any(pos>498) or ktree.query(pos)[0]<minsep:continue
     if utree is not None and utree.query(pos)[0]<5.5:continue
     if any(np.linalg.norm(pos-w)<6 for w in controls+dec):continue
     dec.append(pos)
     if len(dec)>=4:break
    if len(dec)<2:continue
    chosen.append((j,dec));controls.extend(dec)
   for j,dec in chosen:
    for kind,pos in [('target',p[j])]+[('decoy',a) for a in dec]:
     shift=pos-p[j];sn,q,ap,good=measure(im,pos,pa[j]+shift,pb[j]+shift,sigma,rad,known,beam)
     h=H[j];results.append(dict(frame=i,group=group,pilot=int(i in PILOT),kind=kind,h=int(h[0]),k=int(h[1]),l=int(h[2]),pred_x=pos[0],pred_y=pos[1],x=q[0],y=q[1],matched_SNR=sn,accepted=int(good),F2_A=FA[j],F2_B=FB[j],contrast_log=contrast[j],intensity_counts=ap.get('intensity_counts'),aperture_SNR=ap.get('snr_bg'),flags=ap.get('flags','below_matched_threshold'),prediction_separation=np.linalg.norm(pa[j]-pb[j])))
     info['targets' if kind=='target' else 'decoys']+=1;info['accepted_targets' if kind=='target' else 'accepted_decoys']+=int(good)
   frame.append(info)
   if len(frame)%20==0:print('patterns',len(frame),'/',len(TARGET),'new spots',sum(x['accepted_targets'] for x in frame), 'seconds',round(time.time()-t,1),flush=True)
 df=pd.DataFrame(results);fr=pd.DataFrame(frame);bl=pd.DataFrame(base)
 df.to_csv(O/'target_decoy_trials.csv',index=False);fr.to_csv(O/'frame_recovery.csv',index=False);bl.to_csv(O/'baseline_intensities.csv',index=False)
 print(fr.groupby('group')[['raw_read','orientation_eligible','baseline_intensity_spots','targets','decoys','accepted_targets','accepted_decoys']].sum().to_string(),flush=True)
 print('seconds',time.time()-t,flush=True)
if __name__=='__main__':run()

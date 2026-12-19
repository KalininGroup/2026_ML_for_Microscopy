"""Reintegrate only original accepted detector peaks with paired A/B HKLs.
No new peaks, no evidence from missing reflections.
"""
import sys,io,time,zipfile,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from PIL import Image
sys.path[:0]=['batch21','batch23']
import graph_eval as g
O=Path('batch27')
src=Path('step18_inputs/13_intensity_integration.py').read_text();exec(src[src.index('def weights('):src.index('def selftest(')])
S=pd.read_csv('batch25/frame_results.csv');anchors=S[S.dynamic_robust_preference.isin(['A','B'])].set_index('frame').dynamic_robust_preference.to_dict();anchors[206]='B'
PILOT={53,99}
def canonical(h):
 a,b,c=map(int,h);return min((a,b,c),(-a,b,-c),(a,-b,c),(-a,-b,-c))
def main():
 t=time.time();sha=hashlib.file_digest(open('raw_input/raw.zip','rb'),'sha256').hexdigest();assert sha==json.loads(Path('actual_diagnostic/step04/manifest.json').read_text())['raw_sha256']
 known=defaultdict(list)
 for (name,j),v in g.rf.items():known[name].append(v)
 rows=[];audit=[]
 with zipfile.ZipFile('raw_input/raw.zip') as z:
  for i,f in enumerate(g.fs,1):
   name=f['frame'];im=np.array(Image.open(io.BytesIO(z.read(name))));assert im.shape==(512,512)
   rr=known[name];xy=np.array([[float(v['x_refined_px']),float(v['y_refined_px'])] for v in rr]).reshape(-1,2);beam=np.array([float(f['center_x_px']),float(f['center_y_px'])])
   radius=float(np.clip(1.25*np.median([np.sqrt(float(v['fwhm_x_px'])*float(v['fwhm_y_px'])) for v in rr]),3,6)) if rr else 4
   # Anchors keep the exact prior label convention in Step25: paired original accepted centroids only.
   if i in anchors and i in g.profiles:
    r=g.profiles[i];pairs=list(zip(r['ids'],r['h']))
   else:
    pairs=[(v['spot_id'],tuple(int(v[k+'_A']) for k in 'hkl')) for v in g.step07[name] if tuple(int(v[k+'_B']) for k in 'hkl')==(int(v['l_A']),-int(v['k_A']),int(v['h_A']))]
   seen=set();ids=set();n=0;ok=0
   for j,h in pairs:
    h=tuple(h)
    if h==(0,0,0) or h in seen or j in ids or (name,j) not in g.rf:continue
    seen.add(h);ids.add(j);n+=1;v=g.rf[name,j];p=np.array([float(v['x_refined_px']),float(v['y_refined_px'])]);neighbors=xy[np.linalg.norm(xy-p,axis=1)>.75]
    a=integrate(im,p,neighbors,beam,radius);model=float(v['intensity_model_counts'])
    good=bool(a['usable'] and a['intensity_counts']>0 and model>0 and a['large_aperture_counts']>0);ok+=int(good)
    rows.append(dict(frame=i,spot_id=j,h=int(h[0]),k=int(h[1]),l=int(h[2]),x=p[0],y=p[1],model_counts=model,quality_pass=int(good),**a))
   audit.append(dict(frame=i,filename=name,prior_candidate=int(i in g.candidates),pilot=int(i in PILOT),anchor=anchors.get(i,''),original_detected=len(rr),paired_original=n,quality_pass=ok))
   if i%150==0:print('raw',i,'/',664,'seconds',round(time.time()-t,1),flush=True)
 d=pd.DataFrame(rows);a=pd.DataFrame(audit);d.to_csv(O/'observed_intensities.csv',index=False);a.to_csv(O/'raw_audit.csv',index=False)
 print('observed pairs',len(d),'quality pass',int(d.quality_pass.sum()),'frames with pairs',int(a.paired_original.gt(0).sum()),'frames with passed',int(a.quality_pass.gt(0).sum()),flush=True)
if __name__=='__main__':main()

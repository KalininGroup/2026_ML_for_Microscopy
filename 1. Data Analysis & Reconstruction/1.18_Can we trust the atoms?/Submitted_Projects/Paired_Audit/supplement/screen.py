"""Post hoc inspection of local maxima in the four misses and 30 switched reference IDs.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import bootstrap_paths
from pathlib import Path
import argparse
import numpy as np
from scipy.ndimage import maximum_filter,minimum_filter
from scipy.spatial.distance import cdist
import json,csv
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.run import write_csv
from atoms_challenge.baseline import predict
from atoms_challenge.metrics import match_coordinates
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=Path('data'))
p.add_argument('--results',type=Path,default=Path('out'))
p.add_argument('--extra',type=Path,default=Path('extra'))
opt=p.parse_args()
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read(opt.extra/'test'/'missed_references.csv')
dataset=opt.data/'ladder'
ids=sorted(set(r['image_id'] for r in rows))
sample={r['image_id']:r for r in read_manifest(dataset) if r['image_id'] in ids}
reports=[]
for i in ids:
    img,xy=read_sample(dataset,sample[i])
    raw=predict(img)
    im=raw['processed']
    peak9=maximum_filter(im,size=9)
    peak3=maximum_filter(im,size=3)
    y,x=np.indices(img.shape)
    these=[r for r in rows if r['image_id']==i]
    for j,(xx,yy) in enumerate(xy):
        assert float(these[j]['x'])==xx and float(these[j]['y'])==yy
        inside=(x-xx)**2+(y-yy)**2<=4
        m=im[inside].max()
        has3=bool((im[inside]==peak3[inside]).any())
        has9=bool((im[inside]==peak9[inside]).any())
        these[j].update(roi_max=float(m),peak3_any=int(has3),peak9_any=int(has9),
            passes_height=int(m>.25),peak9_above=int(((im[inside]==peak9[inside])&(im[inside]>.25)).any()))
    missed=[r for r in these if r['matched']=='0']
    reports.append(dict(image_id=i,missed=len(missed),below_threshold=sum(r['passes_height']==0 for r in missed),
        with_3_by_3_max=sum(r['peak3_any'] for r in missed),with_9_by_9_max=sum(r['peak9_any'] for r in missed),
        with_9_by_9_over_threshold=sum(r['peak9_above'] for r in missed)))
exp=opt.data/'experimental'
ref=read(opt.results/'pairs'/'references.csv')
sm=[]
for r in read_manifest(exp):
    img,xy=read_sample(exp,r)
    these=[v for v in ref if v['image_id']==r['image_id'] and v['status'] in ['raw_only','gaussian_only']]
    for sigma in (0.,1.):
        a=predict(img,sigma);im=a['processed']
        peak9=maximum_filter(im,size=9); y,x=np.indices(img.shape)
        for u in these:
            xx,yy=float(u['x']),float(u['y'])
            inside=(x-xx)**2+(y-yy)**2<=4
            sm.append(dict(image_id=r['image_id'],reference=u['reference'],status=u['status'],sigma=sigma,x=xx,y=yy,roi_max=im[inside].max(),
                peak9_above=int(((im[inside]==peak9[inside])&(im[inside]>.25)).any()),
                nearest_detection_px=float(np.min(np.linalg.norm(a['xy']-[xx,yy],axis=1)))))
e=opt.extra
write_csv(e/'test'/'detector_screen.csv',rows)
write_csv(e/'test'/'screen_summary.csv',reports)
write_csv(e/'experimental'/'switched_references.csv',sm)
print(reports)
for s in (0.,1.):
    b=[r for r in sm if r['status']=='raw_only' and r['sigma']==s]
    print('raw-only sigma',s,'n',len(b),'dim',sum(1 for r in b if r['roi_max']<=.25),'with_grid',sum(r['peak9_above'] for r in b))
print([r for r in sm if r['reference']=='0' and r['image_id'].endswith('00000-original')])

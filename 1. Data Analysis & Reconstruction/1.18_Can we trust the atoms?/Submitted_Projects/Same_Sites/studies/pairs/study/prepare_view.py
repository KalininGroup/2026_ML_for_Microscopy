"""Derived offline visualization on Wei, with no change to sealed methods."""
from pathlib import Path
import sys,io,base64,json
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
sys.path.insert(0,str(root))
from score import readpred
from sources import fields,old_labels
from scipy.ndimage import map_coordinates,gaussian_filter
from PIL import Image
def gray(x,low,high):
 b=io.BytesIO()
 Image.fromarray(np.uint8(np.clip((x-low)*255/max(high-low,1e-12),0,255))).save(b,format='PNG')
 return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode('ascii')
def profile(a,b,x):
 # Six pixels of additional space on either side of the raw line.
 v=b-a
 axis=v/max(1e-12,np.linalg.norm(v))
 p=np.linspace(a-6*axis,b+6*axis,89)
 return map_coordinates(x,p[:,::-1].T,order=1,mode='nearest')
def number(x):
 return round(float(x),6)if np.isfinite(x) else None
def build():
 catalog={}
 seq=records('wei')
 for tag in ['unet','starter']:
  ix=0;dec=old_labels("wei",tag)
  with np.load(out/'wei'/(tag+'-labels.npz'),allow_pickle=False)as data:q={k:data[k]for k in data.files}
  for idx,((name,g,A,B),(name2,p))in enumerate(zip(fields('wei',tag),readpred('wei',tag),strict=True)):
   row=seq[idx]
   assert row['image_id']==name==name2
   x=loadarray(row,'image');z=gaussian_filter(x,1)
   lo,hi=np.percentile(x,[1.,99.8])
   if name not in catalog:catalog[name]=dict(material=row['material'],scale=1000*float(row['nm']),raw=gray(x,lo,hi),filtered=gray(z,lo,hi))
   item=catalog[name]
   raw=p['e']
   y,ids,_=next(dec)
   raw_ids={i:j for j,i in enumerate(ids[:,0]) if i>=0}
   case=dict(P=[],Q=[])
   for kind in ['P','Q']:
    flags=np.flatnonzero(p['pm' if kind=='P' else 'qm']&1)
    rank=-p['change'] if kind=='P'else p['conf']*np.minimum(1,p['D']/4)
    for k in flags[np.lexsort((flags,-rank[flags]))]:
     i,j=raw[k]
     a,b=A[[i,j],:2]
     u,v=p['link'][k]
     ds=p['change'][k]
     if u>=0 and v>=0:sm=B[[u,v],:2].round(5).tolist()
     else:sm=None
     line=np.stack([profile(a,b,X)for X in [x,z]])
     low=line.min()
     line=((line-low)*100/max(1e-12,line.max()-low)).round(2)
     h=ix+k
     dr=q['derror'][h]
     ref=float(np.linalg.norm(y[raw_ids[i]]-y[raw_ids[j]])) if q['valid'][h] else None
     if q['agree'][h]:
      assert abs(abs(p['length'][k]+ds-ref)-abs(p['length'][k]-ref)-dr)<1e-8
     case[kind].append(dict(k=int(k),ref=None if ref is None else number(ref),a=a.round(5).tolist(),b=b.round(5).tolist(),sm=sm,
           L=number(p['length'][k]),d=number(ds),D=number(p['D'][k]),conf=number(p['conf'][k]),
           f=number(rank[k]),lines=line.tolist(),valid=bool(q['valid'][h]),miss=bool(q['miss'][h]),
           agree=bool(q['agree'][h]),harm=bool(dr>=.5),err=number(dr)))
   item[tag]=case
   ix+=len(raw)
  assert len(q['miss'])==ix
 payload=json.dumps(catalog,ensure_ascii=False,allow_nan=False,separators=(',',':'))
 page=(root/'viewer.template').read_text(encoding='utf8')
 (root/'Inspect pairs.html').write_text(page.replace('@@DATA@@',payload),encoding='utf8')
 print(len(catalog),'fields',len(payload),'characters')
if __name__=='__main__':build()

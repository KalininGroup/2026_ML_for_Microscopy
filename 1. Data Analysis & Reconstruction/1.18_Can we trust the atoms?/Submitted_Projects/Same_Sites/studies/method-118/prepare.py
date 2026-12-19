"""Convert the source file to arrays. Runs no detector. Needs pandas for the pinned loader.
Usage: python -I -B prepare.py <path to dataset.pkl>"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;root=here.parent
sys.path[:0]=[str(root/'benchmark'/'evidence'/'atoms'/'upstream'),str(here)]
from atoms_challenge.restricted_pickle import load
from atoms_challenge.data import to_xy
from atoms_challenge.sources import SOURCES
import common as C
src=Path(sys.argv[1]);h=hashlib.md5()
with src.open('rb') as f:
    for b in iter(lambda:f.read(1<<24),b''):h.update(b)
assert h.hexdigest()==SOURCES['training']['md5'] and src.stat().st_size==SOURCES['training']['bytes']
with src.open('rb') as f:d=load(f,allow_pandas=True)
key=lambda xy:hashlib.sha256(np.round(np.asarray(xy,float),6).tobytes()).hexdigest()
old=set()
for ds in('synthetic','dev'):
    r=C.rd(root/'identity'/'inputs'/ds/'reference.npz')
    for i in range(len(r['cut'])-1):old.add(key(r['values'][r['cut'][i]:r['cut'][i+1]]))
imgs,refs,idx,drop=[],[],[],{'duplicate_of_ladder_scene':0,'fewer_than_two_columns':0,'not_128_square_or_not_finite':0}
for i in range(len(d['images'])):
    x=np.asarray(d['images'][i],float);fr=d['dataframes'][i]
    if x.shape!=(128,128) or not np.isfinite(x).all():drop['not_128_square_or_not_finite']+=1;continue
    xy=to_xy(np.column_stack([fr['x'],fr['y']]),x.shape,'fraction-xy')
    if len(xy)<2:drop['fewer_than_two_columns']+=1;continue
    if key(xy) in old:drop['duplicate_of_ladder_scene']+=1;continue
    try:nv=float(np.mean(np.asarray(fr['Noise_Value'],float)))
    except Exception:nv=None
    imgs.append(x);refs.append(xy);idx.append(dict(image_id='particlelocseg-training-%05d-original'%i,group_id='particlelocseg-training-%05d'%i,source_index=i,noise_value=nv))
C.DATA.mkdir(parents=True,exist_ok=True);np.save(C.DATA/'images.npy',np.stack(imgs))
v=np.concatenate(refs);cut=np.concatenate([[0],np.cumsum([len(r) for r in refs])]).astype(np.int64)
np.savez_compressed(here/'reference.npz',values=v,cut=cut);(here/'index.json').write_text(json.dumps(idx))
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
(here/'prepared.json').write_text(json.dumps(dict(source_md5=h.hexdigest(),source_images=len(d['images']),kept=len(imgs),left_out=drop,reference_columns=int(len(v)),images_npy_sha256=H(C.DATA/'images.npy'),reference_npz_sha256=H(here/'reference.npz'),index_json_sha256=H(here/'index.json')),indent=1))
print(json.loads((here/'prepared.json').read_text()))

"""Verify the mapping and units of all eligible Wei images before transfer.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import bootstrap_paths, argparse
from pathlib import Path
import collections,json,sys,hashlib,csv
import h5py
import numpy as np
from scipy.ndimage import maximum_filter,minimum_filter,label
from atoms_challenge.data import read_manifest,read_sample
from atoms_challenge.prepare import load_names,WEI_AUDITED_SHA256
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=Path('data'))
p.add_argument('--extra',type=Path,default=Path('extra'))
opt=p.parse_args()
opt.extra.mkdir(exist_ok=True,parents=True)
folder=opt.data/'wei'
source=folder.parent/'raw'/'wei_atom.h5'
assert hashlib.sha256(source.read_bytes()).hexdigest()==WEI_AUDITED_SHA256
f=h5py.File(source)
t=f['metadata/table']
string=load_names(t.attrs['values_block_1_kind']);number=load_names(t.attrs['values_block_0_kind'])
meta={}
for row in t:
    info=dict(zip(string,[v.decode().rstrip('\0') for v in row['values_block_1']]))
    info.update(dict(zip(number,map(float,row['values_block_0']))))
    meta[info['key']]=info
out=[]
for r in read_manifest(folder):
    k=r['image_id'][4:]
    m=meta[k]
    img,ref=read_sample(folder,r)
    assert m['Type'].lower().startswith('exp')
    assert np.array_equal(img,f['raw'][k][()].astype('float32'))
    assert np.array_equal(ref,f['coords'][k][()])
    if r['pixel_size_nm']:assert abs(float(r['pixel_size_nm'])*1000-m['pixelsize_pm'])<1.e-10
    lo,hi=np.percentile(img,[1,99]);x=(img-lo)/(hi-lo)
    n=label((x==maximum_filter(x,size=9))&(x>.25)&(x-minimum_filter(x,size=9)>1.e-8))[1]
    out.append(dict(image_id=r['image_id'],material_orientation=m['Material_orientation'],height=img.shape[0],
                    width=img.shape[1],upper_n=n,n_ref=len(ref),pm=m['pixelsize_pm'],group_id=r['group_id']))
assert len(out)==94
print('n images',len(out),'total refs',sum(r['n_ref'] for r in out),'n groups',len(set(r['group_id'] for r in out)))
print('materials',collections.Counter(r['material_orientation'] for r in out))
print('max candidates',[(r['image_id'],r['upper_n'],r['n_ref']) for r in sorted(out,key=lambda r:-r['upper_n'])[:7]])
print('worst stability pair cost MB',round(max(r['upper_n'] for r in out)**2*40/1e6))
f.close()
with (opt.extra/'wei_source_audit.csv').open('w',newline='',encoding='utf-8') as stream:
    writer=csv.DictWriter(stream,fieldnames=out[0])
    writer.writeheader();writer.writerows(out)

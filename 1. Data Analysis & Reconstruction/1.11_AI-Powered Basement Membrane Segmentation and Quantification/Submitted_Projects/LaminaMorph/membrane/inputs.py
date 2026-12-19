from pathlib import Path
import numpy as np
from PIL import Image
EXT={'.png','.tif','.tiff','.nxs'}
def read(path):
    if path.suffix.lower()=='.nxs':
        import h5py
        with h5py.File(path,'r') as f:
            a=f['entry1/measurement/event1/image1/image_2d/real'][()]
    else:
        with Image.open(path) as im:
            if getattr(im,'n_frames',1)!=1 or im.mode=='P':raise ValueError('Expected single grayscale plane')
            a=np.asarray(im)
    if a.ndim!=2 or a.dtype!=np.uint8 or min(a.shape)<512 or a.max()==a.min():
        raise ValueError(f'{path}: use a nonconstant grayscale uint8 plane >=512 per side')
    return a
def cases(paths,scale):
    import csv
    for p in map(Path,paths):
        if p.suffix.lower()=='.csv':
            with p.open(encoding='utf-8-sig',newline='') as f:
                for r in csv.DictReader(f):yield p.parent/r['file'],float(r['nm_px'])
        else:
            for file in sorted(p.iterdir()) if p.is_dir() else [p]:
                if file.suffix.lower() in EXT:yield file,scale
                elif not p.is_dir():raise ValueError(file)

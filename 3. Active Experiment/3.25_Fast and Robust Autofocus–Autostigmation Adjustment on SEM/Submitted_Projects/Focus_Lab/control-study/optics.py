"""One image at a time. No stage coordinates, labels, or field-level normalization."""
import numpy as np
import cv2
from pathlib import Path
import os,hashlib,sys,json
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
base=Path(__file__).parent.resolve()
repo=Path(os.environ.get('TRAVEL_ROOT',base.parent)).resolve()
source=repo/'benchmark/screen/evidence/upstream'
ds=Path(os.environ.get('SEM_DATA','sem_fastgym_v1')).resolve()
sys.path.insert(0,str(source))
from sem_fastgym.oob_synth import GridImages

def image_features(im):
    x=im.astype(np.float32)
    rows=[]
    for i in range(4):
        dx=cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3)
        dy=cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3)
        xx,yy,xy=[cv2.mean(a)[0] for a in (dx*dx,dy*dy,dx*dy)]
        raw=[xx,yy,.5*(xx+yy)+xy,.5*(xx+yy)-xy]
        rows.extend(np.log(np.maximum(1.e-6,raw)))
        if i<3:x=cv2.pyrDown(x)
    return np.array(rows)
def hashed(im):
    return hashlib.sha256(im.tobytes()).hexdigest()

def extract(v):
    grid=GridImages(ds,v)
    coords=grid.offsets()
    pixels=[];keys=[]
    for z in coords:
        im=grid.image(z)
        assert im.shape==(388,388) and im.dtype==np.uint8
        pixels.append(image_features(im));keys.append(hashed(im))
    with (base/'features'/(v+'.npz')).open('xb') as f:
        np.savez_compressed(f,xyz=np.array(coords),keys=np.array(keys,dtype='S64'),x=np.stack(pixels))
    return v,len(pixels)
if __name__=='__main__':
    (base/'features').mkdir(exist_ok=False)
    with ThreadPoolExecutor(max_workers=5) as pool:
        sizes=dict(pool.map(extract,['vol_%02d'%j for j in range(1,41)]))
    assert sum(sizes.values())==25346
    print(len(sizes),'volumes',sum(sizes.values()),'micrographs')

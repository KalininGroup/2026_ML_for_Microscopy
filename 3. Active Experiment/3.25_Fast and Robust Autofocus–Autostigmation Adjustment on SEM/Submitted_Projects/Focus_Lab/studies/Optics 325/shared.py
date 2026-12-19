from pathlib import Path
import numpy as np, cv2, csv, sys, os, json, hashlib
D=Path(__file__).parent
P=Path(os.environ['PACK325'])
V=D.parent/'Decision 325'
sys.path[:0]=[str(P/'code'),os.environ['KG_UP'],str(V)]
from signals import read,VOLS,DATES,one
from sem_fastgym.oob_synth import GridImages
cv2.setNumThreads(1)
def sha(f):
    with open(f,'rb') as a:return hashlib.file_digest(a,'sha256').hexdigest()
def save(f,rows):
    with (D/f).open('x',newline='')as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def energies(a):
    x=cv2.GaussianBlur(a.astype(np.float32),(0,0),2)
    dx=cv2.Sobel(x,cv2.CV_32F,1,0).astype(float)
    dy=cv2.Sobel(x,cv2.CV_32F,0,1).astype(float)
    u,v,w=np.mean(dx**2),np.mean(dy**2),np.mean(dx*dy)
    t=u+v;g=np.hypot(u-v,2*w)
    return np.log(np.maximum(1e-12,[(t-g)/2,t,(t+g)/2]))
def grid(v):return GridImages(Path(os.environ['SEM_DATA']),v,cache_size=2)
def compare(a,b):return (np.sign(np.subtract(a,b))+1)/2
def validate():
    lock=json.loads((D/'lock.json').read_text(encoding='utf-8-sig'))
    for path,old in lock.items():
        assert sha(path)==old,path
    assert len(VOLS)==40 and len(set(DATES.values()))==7


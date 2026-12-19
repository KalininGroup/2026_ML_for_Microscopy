from pathlib import Path
import numpy as np,sys,json,os,csv,itertools,gzip,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
D=Path(__file__).parent
A=D.parent/'Acquisition choice 325'
sys.path.insert(0,str(A))
import acquisition_core as old
from acquisition_core import setup_scene,STUBS,P,E,C,V,one,loadmodel,frame,run,policy,decode,sha,cv2
from sem_twin import imaging
def write(p,rows):
    with (D/p).open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def lockcheck():
    data=json.loads((D/'frozen.json').read_text())
    for name,value in data['digests'].items():
        assert sha(name)==value,name
def features(a):
    s=cv2.GaussianBlur(a.astype(np.float32),(0,0),2)
    dx=cv2.Sobel(s,cv2.CV_32F,1,0).astype(float);dy=cv2.Sobel(s,cv2.CV_32F,0,1).astype(float)
    return dx**2,dx*dy,dy**2
def eig(x,y,z):
    return float(max(0,(x+z-np.hypot(x-z,2*y))/2)),float((x+z+np.hypot(x-z,2*y))/2)
WINDOWS={'full':(0,0,388)}
for r,c in itertools.product(range(3),repeat=2):WINDOWS[f'{r}{c}']=(97*r,97*c,194)
def patch(a,name):
    y,x,n=WINDOWS[name]
    return a[y:y+n,x:x+n]
def local(a):
    xyz=features(a)
    return {name:eig(*(patch(x,name).mean() for x in xyz)) for name in WINDOWS}
def noise_floor(a):
    filt=np.array([1.,-2.,1.],np.float32)
    resp=cv2.filter2D(a.astype('float32'),-1,np.outer(filt,filt))[1:-1,1:-1]
    sigma=1.4826*float(np.median(abs(resp-np.median(resp))))/6.
    impulse=np.zeros((41,41),'float32');impulse[20,20]=1.
    return sigma**2*features(impulse)[0].sum()


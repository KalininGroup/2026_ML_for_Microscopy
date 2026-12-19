from pathlib import Path
from igor2 import binarywave
import cv2,numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter,shift
p=Path(__file__).resolve().parent.parent/'dl_merced'
ids=[2640285817914,2640277631383,2640279560972,2640271252354]
def load(n,i):
    f=p/f'{n}.ibw'
    if not f.exists():
        import subprocess
        subprocess.run(['curl','-fsSL','--max-time','14','-o',str(f),f'https://ucmerced.box.com/index.php?rm=box_download_shared_file&shared_name=spb7ag52o64ahdscqbahuyvs6evp7nsm&file_id=f_{i}'],check=True)
    w=binarywave.load(str(f))['wave']
    return w['wData'][:,:,w['labels'][2][1:].index(b'CurrentTrace')]*1e9
def filt(a):
    return gaussian_filter(a,3)-gaussian_filter(a,15)
a=[load(n,i) for n,i in enumerate(ids,42)]
ref=filt(a[0])
y,x=np.indices(ref.shape)
inside=(x>30)&(x<225)&(y>30)&(y<225)
pts=np.argwhere(inside&(abs(ref)==maximum_filter(abs(ref),41)))
pts=sorted(pts,key=lambda v:-abs(ref[tuple(v)]))[:2]
print('reference yx',np.array(pts).tolist())
for n,m in enumerate(a,42):
    z=filt(m)
    (dx,dy),response=cv2.phaseCorrelate(ref.copy(),z.copy(),cv2.createHanningWindow(ref.shape,cv2.CV_32F))
    aligned=shift(m,(-dy,-dx),order=1,mode='nearest')
    def corr(b): return np.corrcoef(ref[inside],filt(b)[inside])[0,1]
    print(n,'dx dy %.3f %.3f corr %.4f -> %.4f'%(dx,dy,corr(m),corr(aligned)))
    for i,j in pts:
        r=np.hypot(y-i,x-j)
        c=aligned[r<=5].mean()
        bg=aligned[(r>=12)&(r<=20)].mean()
        print(' current bg delta nA %.5f %.5f %.5f'%(c,bg,c-bg))

import cv2,numpy as np
from scipy.ndimage import gaussian_filter as gf
cv2.setNumThreads(1)
a=np.load('field.npy',mmap_mode='r')
def proc(z):
    z=z-np.median(z,axis=0)
    return gf(z,1.5)-gf(z,9)
def trans(x,y):
    s=cv2.matchTemplate(y,x[36:-36,36:-36],cv2.TM_CCOEFF_NORMED)
    q=np.unravel_index(s.argmax(),s.shape)
    return '%3d,%3d %.2f'%(*list(np.array(q)-36),s[q])
for k in range(6):
    x=proc(a[18,k])
    print(k,'paired',trans(x,proc(a[18,k^1])))
    print([trans(x,proc(a[i,k])) for i in [0,1,6,12,17,19,24,32,40,50,60,70,81]])
for i in [0,1,12,18,19,32,40,60,81]:
    print(i+24,trans(proc(a[i,6]),proc(a[i,7])))


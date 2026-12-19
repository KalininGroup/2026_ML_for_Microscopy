"""Estimate native-to-reference displacement using only height, with disjoint held-out tiles."""
import numpy as np
import cv2
from native import ROOT, P, OUT, ROSTER, readscan,save
cv2.setNumThreads(1)
def clean(a):
    a=np.asarray(a,dtype='float32')
    a=a-np.median(a,axis=0);a-=np.median(a,axis=1)[:,None]
    a=cv2.GaussianBlur(a,(0,0),1.2)-cv2.GaussianBlur(a,(0,0),7)
    return np.clip(a/max(1e-20,1.4826*np.median(abs(a-np.median(a)))),-4,4)
def shift(ref,im,limit):
    maps=[[],[]]
    for i,y in enumerate([40,85,130,175]):
        for j,x in enumerate([40,85,130,175]):
            tmpl=ref[y:y+32,x:x+32]; region=im[y-limit:y+32+limit,x-limit:x+32+limit]
            maps[(i+j)%2].append(cv2.matchTemplate(region,tmpl,cv2.TM_CCOEFF_NORMED))
    a,b=[np.median(m,axis=0) for m in maps]
    def peak(m):
        p=np.unravel_index(m.argmax(),m.shape);z=(m[p]-np.median(m))/max(1e-4,np.std(m))
        return np.array(p)-limit,float(z)
    d,z=peak(a);h,zh=peak(b)
    err=np.linalg.norm(d-h); cc=float(b[tuple(d+limit)])
    ok=bool(err<=3 and max(abs(d))<limit and min(z,zh)>3.5 and cc>.10)
    return dict(dy=int(d[0]),dx=int(d[1]),check_dy=int(h[0]),check_dx=int(h[1]),held_error_px=err,held_cc=cc,train_z=z,held_z=zh,supported=ok)
def run():
    rows=[]
    for field in [1,2]:
        fieldref=None
        for start in ROSTER[2*(field-1):2*field]:
            for i in range(82):
                n=start+i;w,lab=readscan(n);im=clean(w['wData'][:,:,lab.index('HeightTrace')]*1e9)
                if i==0:swref=im.copy()
                if fieldref is None:fieldref=im.copy()
                if i%2==0:rep=im.copy()
                for kind,num,f,limit in [('field',ROSTER[(field-1)*2],fieldref,36),('sweep',start,swref,36),('pair',n-i%2,rep,12)]:
                    result=shift(f,im,limit)
                    rows.append(dict(scan=n,reference_scan=num,frame=kind,**result))
        print('registered field',field,flush=True)
    save(OUT/'transforms.csv',rows)
if __name__=='__main__':run()

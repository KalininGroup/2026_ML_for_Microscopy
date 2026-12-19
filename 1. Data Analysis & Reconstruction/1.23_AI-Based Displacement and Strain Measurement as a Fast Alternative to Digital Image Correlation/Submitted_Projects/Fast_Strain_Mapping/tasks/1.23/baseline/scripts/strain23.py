from pathlib import Path
import cv2,numpy as np,time
p=Path('dl_dic/unz/AI_DIC')
for ext in ['bmp','tif']:
    a,b=[cv2.imread(str(next(p.glob(name+'*.'+ext))),0) for name in ['Referenz','Test']]
    start=time.perf_counter()
    y,x=np.mgrid[128:a.shape[0]-128:32,128:a.shape[1]-128:32]
    pts=np.stack([x,y],-1).astype('f').reshape(-1,1,2)
    def flow(a,b,p):
        return cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(61,61),maxLevel=4)[:2]
    q,s=flow(a,b,pts)
    back,t=flow(b,a,q)
    err=np.linalg.norm(back-pts,axis=2).ravel()
    valid=(s&t).ravel().astype(bool)
    ok=valid&(err<1)
    u=(q-pts).reshape(*x.shape,2)
    u[~ok.reshape(x.shape)]=np.nan
    exx=np.gradient(u[:,:,0],32,axis=1)
    eyy=np.gradient(u[:,:,1],32,axis=0)
    np.savez(Path(__file__).resolve().parent.parent/f'{ext}_strain.npz',x=x,y=y,u=u,exx=exx,eyy=eyy)
    print(ext,'kept',ok.sum(),'/',len(pts),'median dx dy px %.4f %.4f'%tuple(np.nanmedian(u,axis=(0,1))),'median FB error px %.4f'%np.median(err[valid]),'median exx eyy %.6f %.6f'%(np.nanmedian(exx),np.nanmedian(eyy)),'seconds %.4f'%(time.perf_counter()-start))

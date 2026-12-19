from basis import *
from concurrent.futures import ProcessPoolExecutor
def measure(a):
    x=cv2.GaussianBlur(a.astype('float32'),(0,0),2)
    dx=cv2.Sobel(x,cv2.CV_32F,1,0).astype(float);dy=cv2.Sobel(x,cv2.CV_32F,0,1).astype(float)
    e=np.linalg.eigvalsh([[np.mean(dx**2),np.mean(dx*dy)],[np.mean(dx*dy),np.mean(dy**2)]])
    return np.log(np.maximum(1e-12,[min(e),sum(e)]))
def trial(idx):
    t=setup_scene(idx)
    rows=[]
    for mag,n,name in [(250000,388,'wide'),(500000,388,'tight'),(250000,776,'fine')]:
        for axis,p in enumerate([(0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]):
            for rep in range(16 if n==388 else 3):
                seed=3100000+100*idx+rep
                img,info=scan(t,idx,mag,p,seed,n)
                clean=info['_clean']/info['electrons_per_pixel']
                gain=.3/imaging.reference_level('AsB' if t.st.detector=='aBSD' else t.st.detector,t.st.volts*1e-3)
                quant=imaging._to8(clean*gain,t.st)
                rng=np.random.default_rng(seed)
                ne=info['electrons_per_pixel']
                noisy=rng.poisson(info['_clean']).astype(np.float32)/ne if ne<5e4 else clean
                noisy=noisy*gain+rng.normal(0,.01,clean.shape).astype('float32')
                assert np.array_equal(imaging._to8(noisy,t.st),img)
                for typ,im in [('frame',img),('signal',clean),('quantized',quant),('unclipped',noisy)]:
                    if typ in ('signal','quantized') and rep: continue
                    views={name:im}
                    if n==776:
                        views['crop']=im[194:582,194:582]
                        views['binned']=cv2.resize(im.astype(np.float32),(388,388),interpolation=cv2.INTER_AREA)
                    if name=='wide':
                        views['crop_coarse']=im[97:291,97:291]
                        views['digital']=cv2.resize(views['crop_coarse'],(388,388),interpolation=cv2.INTER_LINEAR)
                    for view,arr in views.items():
                        w,tr=measure(arr)
                        multi=one(arr)[0] if typ=='frame' else np.mean([measure_multi(arr,k) for k in range(4)])
                        rows.append(dict(field=STUBS[idx][0],view=view,source=typ,rep=rep,idx=axis,weak=w,trace=tr,multi=multi,clip=np.mean((arr==255)|(arr==0)),
                            fov_nm=info['field_width_m']*1e9,width=n,defocus_um=info['defocus_m']*1e6,
                            sigma1_px=info['psf_sigma_m'][0]/info['pixel_size_m'],sigma2_px=info['psf_sigma_m'][1]/info['pixel_size_m']))
    return rows
def measure_multi(a,k):
    a=a.astype(np.float32)
    for _ in range(k):a=cv2.pyrDown(a)
    return np.log(max(1e-12,float(np.mean(cv2.Sobel(a,cv2.CV_32F,1,0)**2+cv2.Sobel(a,cv2.CV_32F,0,1)**2))))
if __name__=='__main__':
    lockcheck()
    with ProcessPoolExecutor(4)as pool:res=[r for g in pool.map(trial,range(8))for r in g]
    save('surfaces.csv',res)


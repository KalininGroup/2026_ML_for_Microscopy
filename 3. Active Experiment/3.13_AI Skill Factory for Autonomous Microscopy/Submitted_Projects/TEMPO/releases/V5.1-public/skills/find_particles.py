"""Segment phase-contrast powder images and project detections to the starting stage frame."""
import numpy as np
from scipy import ndimage as nd
from skimage.measure import regionprops
from autoscript_tem_microscope_client.enumerations import CameraType


SKILL=dict(name='find_particles',task='find_particles',description='Locate powder particles by equivalent diameter and elongation',instrument='TEM',parameters={'size_nm':'diameter range','aspect':'aspect range'})
def align(ref,wide):
    # Match the original field in the wider phase-contrast view at common sampling.
    from scipy.signal import fftconvolve
    pitch=wide.metadata.binary_result.pixel_size.x
    if not np.isfinite(pitch) or pitch<=0:raise ValueError('Invalid pixel pitch')
    scale=ref.metadata.binary_result.pixel_size.x/pitch
    if not .64<=scale<=1.9: return 0.,0.
    if ref.data.ndim!=2 or not np.isfinite(ref.data).all():raise ValueError('Invalid reference')
    if min(ref.data.shape)*scale<1301:return 0.,0.
    def feature(a):
        a=a.astype('f')
        b=nd.gaussian_filter(a,2)-nd.gaussian_filter(a,10)
        return np.clip(b,-6*b.std(),6*b.std())
    a=feature(nd.zoom(ref.data.astype('f'),scale,order=1))
    h=a.shape[0]//2
    a=a[h-650:h+650,h-650:h+650]
    b=feature(wide.data[1200:2896,1200:2896])
    c=fftconvolve(b,a[::-1,::-1],mode='valid')
    peak=np.unravel_index(abs(c).argmax(),c.shape)
    if abs(c[peak])<=5*c.std(): return 0.,0.
    dy,dx=(np.array(c.shape)//2-peak)*pitch*1e9
    t=np.deg2rad(83.717)
    return np.cos(t)*dx+np.sin(t)*dy,np.sin(t)*dx-np.cos(t)*dy


def components(mask,px,shift):
    bg,_=nd.label(~mask)
    border=np.unique(np.concatenate((bg[0],bg[-1],bg[:,0],bg[:,-1])))
    outside=np.zeros(int(bg.max())+1,bool)
    outside[border]=True
    outside[0]=False
    lab,count=nd.label(~outside[bg])
    del bg
    if count>60000:
        return
    angle=np.deg2rad(83.717)
    c,s=np.cos(angle),np.sin(angle)
    cy,cx=(np.array(mask.shape)-1)/2
    for j,sl in enumerate(nd.find_objects(lab),1):
        obj=lab[sl]==j
        area=int(obj.sum())
        if not 9<=area<=12000: continue
        y,x=np.nonzero(obj)
        u,v=x.mean(),y.mean()
        dx=(sl[1].start+u-cx)*px
        dy=(sl[0].start+v-cy)*px
        a,b=c*dx+s*dy+shift[0],s*dx-c*dy+shift[1]
        if max(abs(a),abs(b))>3000:continue
        x=x-u;y=y-v
        xx,xy,yy=x@x,x@y,y@y
        disc=np.hypot(xx-yy,2*xy)
        ratio=np.sqrt((xx+yy+disc)/max(area/8.,xx+yy-disc))
        yield a,b,2*px*np.sqrt(area/np.pi),ratio,obj

def close(mask,width):
    # Separable square closing. Only the central survey region is used.
    radius=width//2
    for op in (np.logical_or,np.logical_and):
        for axis in (0,1):
            v=mask.swapaxes(axis,0)
            out=v.copy()
            for delta in range(1,radius+1):
                op(out[delta:],v[:-delta],out=out[delta:])
                op(out[:-delta],v[delta:],out=out[:-delta])
            mask=out.swapaxes(axis,0)
    return mask

def detect(data,px,shift,size_nm,aspect):
    a=data.astype('f')
    if a.ndim!=2 or not np.isfinite(a).all() or not np.isfinite(px) or px<=0:
        raise ValueError('Invalid image or calibration')
    # Approximate the slow background at fourfold reduced resolution.
    h,w=a.shape
    if h%4 or w%4:raise ValueError('Expected binned camera dimensions')
    coarse=a.reshape(h//4,4,w//4,4).mean(axis=(1,3))
    bg=nd.zoom(nd.gaussian_filter(coarse,3.5),4,order=1,grid_mode=True,mode='nearest')
    dark=bg-nd.gaussian_filter(a,1.5)
    noise=np.median(abs(dark[::5,::5]))/.67449
    if noise<=0:return []
    needle=aspect[0]>=3
    # Relative dark and bright tails distinguish broad halos from thin broken edges.
    low,high=np.percentile(dark[::4,::4],[.5,99.5])
    if high<5*noise:return []
    blend=float(np.clip((3.-high/max(-low,noise))/1.65,0,1))
    large=size_nm[0]>=40
    threshold=2.5
    width=3
    if blend>.45:
        if needle and size_nm[0]<20:
            threshold,width=3.5,5
        elif large and not needle:
            threshold,width=2.5,7
        elif not needle and size_nm[0]>=20:
            threshold,width=2.5,5
    # Close short breaks in phase-contrast contours before filling their interiors.
    broad_rod=needle and large and blend<.45
    mask=dark>threshold*noise
    if not broad_rod:
        mask=close(mask,width)
    found=[]
    for x,y,d,r,obj in components(mask,px,shift):
        if needle:
            if r<=(1.45 if broad_rod else 1.7):continue
            # Correct foreshortening with a bounded width-based estimate.
            bias=4-blend*(3.5 if size_nm[0]<20 else 6)
            exponent=.45-.15*blend if large else .45
            if large:bias=4-4*blend
            cd=d*.93*(min(6,max(1.5,r))/4)**(-exponent)-bias
        else:
            if r>1.45:continue
            cd=d*.99-(4-3*blend)
        if not size_nm[0]<=cd<=size_nm[1]:continue
        if regionprops(obj.astype(np.uint8))[0].solidity<(.8 if broad_rod else .5):continue
        found.append([float(x),float(y)])
    return found

def run(m,size_nm,aspect,**params):
    for bounds in (size_nm,aspect):
        if len(bounds)!=2 or not np.isfinite(bounds).all() or not 0<bounds[0]<=bounds[1]:
            raise ValueError('Invalid range')
    p=m.specimen.stage.position
    mag=m.optics.magnification
    f=m.optics.focusing.tem
    old,df,brightness=mag.value,f.defocus,m.optics.intensity
    try:
        m.optics.intensity=.65
        ref=m.acquisition.acquire_camera_image(CameraType.BM_CETA,2048,4.)
        mag.value=min(mag.available_values,key=lambda v:abs(v.nominal-9000))
        m.optics.intensity=.69
        f.defocus=-8e-6
        im=m.acquisition.acquire_camera_image(CameraType.BM_CETA,4096,6.)
        shift=align(ref,im)
        coords=detect(im.data,im.metadata.binary_result.pixel_size.x*1e9,shift,size_nm,aspect)
        return {'positions_nm':[[float(p.x*1e9+x),float(p.y*1e9+y)] for x,y in coords]}
    finally:
        try:
            mag.value=old
        finally:
            try:
                f.defocus=df
            finally:
                m.optics.intensity=brightness

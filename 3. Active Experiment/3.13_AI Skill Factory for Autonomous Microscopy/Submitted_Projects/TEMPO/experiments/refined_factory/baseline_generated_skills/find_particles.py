"""Segment phase-contrast powder images and project detections to the starting stage frame."""
import numpy as np
from scipy import ndimage as nd
from skimage.measure import regionprops
from autoscript_tem_microscope_client.enumerations import CameraType
SKILL=dict(name='find_particles',task='find_particles',description='Locate powder particles by equivalent diameter and elongation',instrument='TEM',parameters={'size_nm':'diameter range','aspect':'aspect range'})
def objects(a,px,threshold=5.):
    a=a.astype('f')
    dark=nd.gaussian_filter(a,14)-nd.gaussian_filter(a,1.5)
    noise=np.median(abs(dark[::5,::5]))/.67449
    mask=dark>threshold*noise
    labels,n=nd.label(nd.binary_fill_holes(mask))
    angle=np.deg2rad(83.717)
    c,s=np.cos(angle),np.sin(angle)
    for r in regionprops(labels):
        if r.area<9 or r.area>12000 or r.solidity<.5: continue
        y,x=(np.array(r.centroid)-(np.array(a.shape)-1)/2)*px
        xw,yw=c*x+s*y,s*x-c*y
        if max(abs(xw),abs(yw))>3000: continue
        ratio=r.axis_major_length/max(1.,r.axis_minor_length)
        d=r.equivalent_diameter_area*px
        yield xw,yw,d,ratio
def run(m,size_nm,aspect,**params):
    p=m.specimen.stage.position
    mag=m.optics.magnification
    f=m.optics.focusing.tem
    old,df,brightness=mag.value,f.defocus,m.optics.intensity
    try:
        mag.value=min(mag.available_values,key=lambda v:abs(v.nominal-9000))
        m.optics.intensity=.69
        f.defocus=-8e-6
        im=m.acquisition.acquire_camera_image(CameraType.BM_CETA,4096,6.)
        found=[]
        for x,y,d,ar in objects(im.data,im.metadata.binary_result.pixel_size.x*1e9):
            needle=ar>2.3
            diameter=d*(.80 if needle else .86)
            if needle==(aspect[0]>=3) and size_nm[0]<=diameter<=size_nm[1]:
                found.append([float(p.x*1e9+x),float(p.y*1e9+y)])
        return {'positions_nm':found}
    finally:
        mag.value=old
        f.defocus=df
        m.optics.intensity=brightness

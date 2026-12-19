"""Single-tile raster for the benchmark's 2 micrometre square, using a high-resolution field."""
import numpy as np
from scipy import ndimage as nd
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
SKILL=dict(name="raster_count",task="raster_count",description="Count contrast peaks in a rotated stage window",instrument="TEM",parameters={"region_nm":"xmin ymin xmax ymax"})
def count(a,px,w,h,sigma=5.,threshold=12.):
    a=a.astype('f')
    response=nd.gaussian_filter(a,sigma*3)-nd.gaussian_filter(a,sigma)
    noise=np.median(abs(response[::4,::4]))/.67449
    labels,_=nd.label(response>threshold*noise)
    # Reject extended hole rims, which produce many local maxima on the same boundary.
    centers=[]
    for box in nd.find_objects(labels):
        spans=[q.stop-q.start for q in box]
        if min(spans)>=4 and max(spans)<50 and max(spans)<2.4*min(spans):
            centers.append([(q.start+q.stop-1)/2 for q in box])
    if not centers: return 0
    y,x=(np.array(centers)-(np.array(a.shape)-1)/2).T*px
    angle=np.deg2rad(83.77)
    c,s=np.cos(angle),np.sin(angle)
    return int(np.sum((abs(c*x+s*y)<w/2)&(abs(s*x-c*y)<h/2)))
def run(m,region_nm,**params):
    x,y,X,Y=region_nm
    stage=m.specimen.stage
    p=stage.position
    f=m.optics.focusing.tem
    old,brightness=f.defocus,m.optics.intensity
    try:
        stage.absolute_move(StagePosition(x=float((x+X)*5e-10),y=float((y+Y)*5e-10)))
        m.optics.intensity=.69
        f.defocus=-8e-6
        im=m.acquisition.acquire_camera_image(CameraType.BM_CETA,4096,6.)
        px=im.metadata.binary_result.pixel_size.x*1e9
        if np.hypot(X-x,Y-y)>im.data.shape[0]*px: raise ValueError('Region exceeds single tile')
        return {'count':count(im.data,px,X-x,Y-y)}
    finally:
        f.defocus=old
        m.optics.intensity=brightness
        stage.absolute_move(StagePosition(x=p.x,y=p.y))

"""Single-tile raster for the benchmark's 2 micrometre square, using a high-resolution field."""
import numpy as np
from scipy import ndimage as nd
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from math import sqrt

# __KERNEL__

SKILL=dict(name="raster_count",task="raster_count",description="Count contrast peaks in a rotated stage window",instrument="TEM",parameters={"region_nm":"xmin ymin xmax ymax"})
def count(a,px,w,h,sigma=5.,threshold=12.):
    a=a.astype('f')
    response=nd.gaussian_filter(a,sigma*3)-nd.gaussian_filter(a,sigma)
    noise=np.median(abs(response[::4,::4]))/.67449
    labels,_=nd.label(response>threshold*noise)
    # Reject extended hole rims, which produce many local maxima on the same boundary.
    angle=np.deg2rad(83.77)
    geometry=[a.shape[0],float(px),w,h,float(np.cos(angle)),float(np.sin(angle))]
    return sum(choose([r.start,r.stop,c.start,c.stop],geometry) for r,c in nd.find_objects(labels))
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

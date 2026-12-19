"""Single-tile raster for the benchmark's 2 micrometre square, using a high-resolution field."""
import numpy as np
from scipy import ndimage as nd
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from math import sqrt

def choose(xs, ys):
    row_start = xs[0]
    row_stop = xs[1]
    col_start = xs[2]
    col_stop = xs[3]
    side = ys[0]
    nm_per_pixel = ys[1]
    roi_w = ys[2]
    roi_h = ys[3]
    cos_a = ys[4]
    sin_a = ys[5]
    if row_start <= 0 or col_start <= 0 or row_stop >= side or (col_stop >= side):
        return False
    row_span = row_stop - row_start
    col_span = col_stop - col_start
    if row_span < 4 or col_span < 4 or row_span >= 50 or (col_span >= 50):
        return False
    big = max(row_span, col_span)
    small = min(row_span, col_span)
    if big >= 2.4 * small:
        return False
    center_row = (row_start + row_stop - 1) / 2.0
    center_col = (col_start + col_stop - 1) / 2.0
    img_center = (side - 1) / 2.0
    y_px = center_row - img_center
    x_px = center_col - img_center
    x_nm = x_px * nm_per_pixel
    y_nm = y_px * nm_per_pixel
    sx = cos_a * x_nm + sin_a * y_nm
    sy = sin_a * x_nm - cos_a * y_nm
    half_w = roi_w / 2.0
    half_h = roi_h / 2.0
    if sx <= -half_w or sx >= half_w or sy <= -half_h or (sy >= half_h):
        return False
    return True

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

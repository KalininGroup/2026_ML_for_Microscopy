"""Two overlapping TEM fields registered in the start frame, stitched at detection level."""
import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = dict(name="raster_count", task="raster_count", instrument="TEM",
             description="Register overlapping fields and count compact particles",
             parameters={"region_nm":"xmin ymin xmax ymax"})

# SA 8600 camera rotation, x right and y down.
ANGLE = np.deg2rad(83.72)
ROT = np.array([[np.cos(ANGLE),np.sin(ANGLE)],[np.sin(ANGLE),-np.cos(ANGLE)]])

def blur(a, sigma):
    # Reflect without duplicating the outermost pixel. Use the float filter support.
    radius = max(1, int(round(8*sigma+1))//2)
    # Filter contiguous rows. Reflect each row first so a kernel at a retained
    # pixel never reaches its neighbour row. Transpose twice for axis 0 then 1.
    def rows(x):
        padded = np.pad(x, ((0, 0), (radius, radius)), mode="reflect")
        filtered = nd.gaussian_filter1d(padded.ravel(), sigma, radius=radius)
        return filtered.reshape(padded.shape)[:, radius:-radius]
    return rows(rows(a.T).T)

def register(a, b, px):
    """Estimate second centre relative to first via linear (non-wrapping) correlation."""
    n = 1024
    def feature(im):
        if im.shape == (n,n):
            f = im.astype('f')
        elif im.shape == (2*n,2*n):
            a = im.astype('f')
            f = (a[::2,::2]+a[::2,1::2]+a[1::2,::2]+a[1::2,1::2])*.25
        else:
            raise ValueError('Expected a 1024 or 2048 square survey')
        z = blur(f,3) - blur(f,.65)
        return np.clip(z / max(float(z.std()),1e-6), -4, 4)
    corr = fftconvolve(feature(a),feature(b)[::-1,::-1],mode='full')
    y,x = np.unravel_index(corr.argmax(),corr.shape)
    delta = np.array([x-n+1,y-n+1])*px*len(b)/n @ ROT
    return delta, float(corr[y,x]/max(1e-6,corr.std()))

def points(im, px, threshold=5.):
    a = im.astype('f')
    s = 3.67/px
    z = blur(a,3*s) - blur(a,s)
    noise = max(1e-6,float(np.median(abs(z[::4,::4]))/.67449))
    labels, n = nd.label(z > threshold*noise)
    if not n:
        return np.empty((0,2))
    boxes = nd.find_objects(labels, max_label=n)
    x,y,w,h = np.asarray([(c.start,r.start,c.stop-c.start,r.stop-r.start)
                          for r,c in boxes]).T
    small,big = np.minimum(w,h),np.maximum(w,h)
    valid = ((small*px>=2.85)&(big*px<36.7)&(big<2.4*small)
             &(x>0)&(y>0)&(x+w<im.shape[1])&(y+h<im.shape[0]))
    xy = np.stack([x+w/2,y+h/2],1)[valid]
    return (xy-len(im)/2)*px @ ROT

def stitch(a,b,delta,goal,half):
    """Voronoi seam. Use the nearest optical axis, breaking ties in favour of tile B."""
    def inside(xy):
        return (abs(xy-goal)<half).all(axis=1)
    mid = delta@delta/2
    return int(np.sum(inside(a)&(a@delta<mid)) +
               np.sum(inside(b+delta)&((b+delta)@delta>=mid)))

def estimate(ref,im,px,goal,half):
    delta,confidence = register(ref,im,px)
    if confidence<12 or np.linalg.norm(delta-goal) > .65*np.linalg.norm(goal)+200:
        # No reliable correspondence. Use the nominal target-centred field.
        delta = goal
        a = np.empty((0,2))
        b = points(im,px)
        n = int(np.sum((abs(b)<half).all(axis=1)))
    else:
        a,b = points(ref,px),points(im,px)
        n = stitch(a,b,delta,goal,half)
    return round(n*1.03)

def run(m,region_nm,**params):
    x,y,X,Y = region_nm
    st = m.specimen.stage
    p = st.position
    goal = np.array([(x+X)/2-p.x*1e9,(y+Y)/2-p.y*1e9])
    half = np.array([X-x,Y-y])/2
    mag = m.optics.magnification
    f = m.optics.focusing.tem
    old,df,bright = mag.value,f.defocus,m.optics.intensity
    try:
        mag.value = min(mag.available_values,key=lambda v:abs(v.nominal-8600))
        m.optics.intensity = .69
        f.defocus = -8e-6
        ref = m.acquisition.acquire_camera_image(CameraType.BM_CETA,2048,6.)
        st.absolute_move(StagePosition(x=float((x+X)*5e-10),y=float((y+Y)*5e-10)))
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA,2048,6.)
        px = im.metadata.binary_result.pixel_size.x*1e9
        if np.linalg.norm(half)>=len(im.data)*px/2:
            raise ValueError("Region too large for survey")
        return {'count':estimate(ref.data,im.data,px,goal,half)}
    finally:
        mag.value = old
        f.defocus = df
        m.optics.intensity = bright
        st.absolute_move(StagePosition(x=p.x,y=p.y))

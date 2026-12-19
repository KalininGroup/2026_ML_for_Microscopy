"""Conservative growth of visible-substrate seeds using measured focus."""
import cv2
import numpy as np


def candidate_band(seed, radius):
    """Pixel centres within the fixed physical distance of original seeds."""
    if not np.any(seed):
        return np.zeros(seed.shape,bool)
    distance=cv2.distanceTransform((~seed).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return (distance<=radius) & ~seed


def focus_evidence(frames, positions, anchor, window):
    """Compare near-substrate sharpness to the best higher focus plane.

    Each detector is evaluated on its own acquired grid, avoiding peaks
    produced solely by interpolation of missing detector frames.
    """
    indices=np.array([i for i,frame in enumerate(frames) if frame is not None])
    if len(indices)<3:
        raise ValueError('Need at least three measured WD planes per detector')
    wd=positions[indices]
    step=float(np.median(np.diff(wd)))
    floor=indices[np.argmin(abs(wd-anchor))]
    upper=indices[(wd>anchor+max(.65*step,1.e-6)) & (indices!=floor)]
    if not len(upper):
        return np.zeros_like(frames[floor],dtype='f')
    def sharp(frame):
        image=frame.astype('f')
        detail=cv2.GaussianBlur(image,(0,0),.8)-cv2.GaussianBlur(image,(0,0),1.8)
        return cv2.blur(detail*detail,(window,window))
    low=sharp(frames[floor])
    high=np.zeros_like(low)
    for i in upper:
        np.maximum(high,sharp(frames[i]),out=high)
    peak=np.maximum(low,high)
    noise=max(.05,.08*float(np.median(peak[::8,::8])))
    return (low-high)/(low+high+noise)


def connected_growth(seed, allowed, radius):
    """Grow from a confident seed and never cross an unsupported pixel."""
    reached=seed.copy()
    kernel=np.ones((3,3),dtype='uint8')
    for _ in range(max(1,int(np.ceil(1.5*radius)))):
        grown=cv2.dilate(reached.astype('uint8'),kernel).astype(bool)
        moved=grown&allowed&~reached
        if not moved.any():
            break
        reached|=moved
    return reached&~seed


def expand_substrate(height, seed, frames, positions, pixel_um, radius_um=.5):
    """Return proposed new substrate pixels and a footprint-matched control."""
    if len(frames)!=2 or seed.shape!=height.shape or pixel_um<=0:
        raise ValueError('Require two detector stacks, an aligned seed mask and a positive pixel size')
    radius=radius_um/pixel_um
    band=candidate_band(seed,radius)
    if not band.any():
        return band,band,None
    anchor=float(np.median(height[seed]))
    step=float(positions[1]-positions[0])
    # Use physical height relative to the first plane, consistent with the map.
    z=np.asarray(positions)-positions[0]
    win=int(np.clip(round(.22/pixel_um),5,19))|1
    lens,se=[focus_evidence(stack,z,anchor,win) for stack in frames]
    # At least one real detector must favour the low plane. Strong opposing
    # evidence in the other detector rejects the pixel.
    supported=(np.maximum(lens,se)>.025)&(np.minimum(lens,se)>-.30)
    # The best existing height map can reject well-resolved upper features
    # that individual focus windows may have mixed with the pore interior.
    supported &= height<=anchor+max(1.25*step,1.5)
    return connected_growth(seed,band&supported,radius),band,anchor


def apply_extension(height, added, anchor):
    """Change only newly supported pixels, preserving the original seed map."""
    if anchor is None:
        return height.copy()
    return np.where(added,anchor,height).astype(height.dtype,copy=False)

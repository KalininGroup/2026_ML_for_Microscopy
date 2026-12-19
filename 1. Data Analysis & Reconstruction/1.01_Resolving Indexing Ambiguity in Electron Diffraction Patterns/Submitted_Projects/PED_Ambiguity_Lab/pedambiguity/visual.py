"""Display-only enhancement of original diffraction pixels.

Never use these transformed values as measured intensities or centroid inputs.
All operations preserve the original detector grid; no resampling or inpainting.
"""
from io import BytesIO
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,median_filter
DEFAULT_VIEW=dict(low=5.,high=99.8,gamma=1.,scale="log",denoise="none",sigma=.7,background=0.)
def validate_view(value=None):
    if value is None:value={}
    if not isinstance(value,dict):raise ValueError("View settings must be an object")
    if set(value)-set(DEFAULT_VIEW):raise ValueError("Unknown view setting")
    v={**DEFAULT_VIEW,**value}
    for key in ("low","high","gamma","sigma","background"):
        try:v[key]=float(v[key])
        except (ValueError,TypeError):raise ValueError("Invalid "+key)
        if not np.isfinite(v[key]):raise ValueError("Invalid "+key)
    if not 0<=v["low"]<=90 or not 90<=v["high"]<=100 or v["low"]>=v["high"]:raise ValueError("Invalid contrast percentiles")
    if not .3<=v["gamma"]<=2.5 or not 0<=v["sigma"]<=1.5:raise ValueError("Invalid gamma or smoothing")
    if not (v["background"]==0 or 8<=v["background"]<=32):raise ValueError("Background scale must be off or 8–32 pixels")
    if v["scale"] not in ("linear","log","asinh") or v["denoise"] not in ("none","gaussian","median"):raise ValueError("Invalid display mode")
    return v

def enhanced_pixels(raw,view=None):
    """Return an 8-bit view only. Raw array is never modified."""
    v=validate_view(view);a=np.asarray(raw,dtype=np.float64)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all():raise ValueError("Invalid detector pixels")
    if v["denoise"]=="gaussian" and v["sigma"]>0:a=gaussian_filter(a,v["sigma"],mode="reflect")
    elif v["denoise"]=="median":a=median_filter(a,size=3,mode="reflect")
    if v["background"]>0:a=a-gaussian_filter(a,v["background"],mode="reflect")
    lo,hi=np.percentile(a,[v["low"],v["high"]]);span=float(hi-lo)
    if span<=0:return np.zeros(a.shape,dtype=np.uint8)
    a=np.clip(a-lo,0,span)
    if v["scale"]=="log":a=np.log1p(a)/np.log1p(span)
    elif v["scale"]=="asinh":a=np.arcsinh(10*a/span)/np.arcsinh(10.)
    else:a=a/span
    return np.uint8(np.clip(a**v["gamma"],0,1)*255)

def view_png(raw,view=None):
    buf=BytesIO()
    Image.fromarray(enhanced_pixels(raw,view)).save(buf,format="PNG")
    return buf.getvalue()

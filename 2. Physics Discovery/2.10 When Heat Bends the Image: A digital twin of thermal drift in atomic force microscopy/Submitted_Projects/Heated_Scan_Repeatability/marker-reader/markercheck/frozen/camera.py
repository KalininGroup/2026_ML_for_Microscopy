import numpy as np
GRID=np.linspace(-336.,336.,31)
Y,X=np.meshgrid(GRID,GRID,indexing='ij')
BORDER=(np.maximum(abs(X),abs(Y))>=310)
def camera(z):
    if z.shape!=(31,31) or not np.isfinite(z).all():return None
    offset=np.median(z[BORDER]);w=(z-offset).clip(min=0.)
    w[w<1.2]=0.
    if not (230.<w.sum()<600. and w.max()>4.):return None
    # Peak moves opposite the scanner displacement.
    loc=np.array([-np.sum(w*X)/w.sum(),-np.sum(w*Y)/w.sum(),offset])
    if np.max(abs(loc[:2]))>225.:return None
    return loc
def reading(survey,patch):
    a=camera(survey);b=camera(patch)
    return None if a is None or b is None else b-a


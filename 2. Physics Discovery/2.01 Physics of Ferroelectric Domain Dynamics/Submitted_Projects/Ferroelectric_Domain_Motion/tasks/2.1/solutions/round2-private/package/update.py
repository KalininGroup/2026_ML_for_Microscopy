"""Conserve spatial support when boundaries fill much of the field."""
import numpy as np
from scipy import ndimage as ndi
from metrics import wall

def refine(prefix,t,prev,last,proposed):
    # A sudden departure from saturation has no reliable local velocity.
    if min(prev.mean(),1-prev.mean()) < .01:
        return last
    edge=wall(last)
    if not edge.any():
        return last
    # In a crowded field, learned transition rates can collapse thin regions.
    # Preserve the old mask around any wall with no nearby projected successor.
    if np.mean(ndi.distance_transform_edt(~edge)<=3) >= .40:
        unsupported=edge & ~ndi.maximum_filter(wall(proposed),size=3)
        return np.where(ndi.maximum_filter(unsupported,size=5),last,proposed)
    return proposed

"""Online phase forecasts. The caller supplies only completed observations."""
import numpy as np
from scipy import ndimage as ndi
from movie import mask, threshold

def box(a, width):
    return ndi.uniform_filter(a.astype(float), width)

def forecast(prefix, method):
    if prefix.ndim != 3 or len(prefix)<3 or not np.isfinite(prefix).all():
        raise ValueError("need at least three finite completed phase images")
    t = threshold(prefix)
    a,b,c = prefix[-3:]
    last = mask(c,t)
    if method == "copy":
        return t,last
    if method == "vote":
        return t, (mask(a,t).astype(int)+mask(b,t)+last) >= 2
    if method == "trend":
        # Estimate site occupancy from unfiltered phase, remove isolated excursions,
        # propagate a local change shared across a larger patch.
        x,y,z = [box(frame>t,5) for frame in (a,b,c)]
        drift = box(z-x,17)/2
        return t, (.65*z+.25*y+.10*x+1.45*drift) > .5
    if method in ("rates", "bounded", "phase"):
        # Estimate next occupancy conditional on current majority strength,
        # previous majority and surrounding phase. Calibration is b -> c only.
        x,y,z = [box(frame>t,5) for frame in (a,b,c)]
        def features(prev,now):
            strength = np.rint(25*now).astype(int)
            old = np.rint(5*prev).astype(int)
            context = np.rint(6*box(now,11)).astype(int)
            return strength*42+old*7+context
        ids = features(x,y).ravel()
        votes = np.bincount(ids,weights=last.ravel().astype(float)-.5,minlength=26*42)
        estimate = votes[features(y,z)] + 16*(z-.5)
        if method=="rates":
            return t, estimate>0
        # A homogeneous patch cannot supply evidence for displacement.
        # Prevent a large calibrated bin from flipping the entire background.
        mixed = ndi.maximum_filter(last,size=7) != ndi.minimum_filter(last,size=7)
        if method=="phase":
            # Use continuous phase only when the binary neighborhood splits.
            def margin(frame):
                return np.rint(3*box(np.clip((frame-t)/35,-1,1),5)).astype(int)+3
            def context(now, frame):
                return np.rint(now*25).astype(int)*7 + margin(frame)
            evidence = np.bincount(context(y,b).ravel(),weights=last.ravel().astype(float)-.5,minlength=26*7)
            counts = np.bincount(context(y,b).ravel(),minlength=26*7)
            raw = (evidence/(counts+32))[context(z,c)]
            support = np.bincount(ids,minlength=26*42)[features(y,z)]
            estimate = estimate/(support+16) + raw
        return t, np.where(mixed,estimate>0,last)
    if method == "shrink":
        # Stronger spatial smoothing when the entire phase field has collapsed
        # into a narrow band near the threshold.
        x,y,z = [box(frame>t,5) for frame in (a,b,c)]
        noisy = np.mean(abs(c-t)<15)>.60
        if noisy:
            estimate = .35*z+.25*y+.15*x+.25*box(z,15)
        else:
            estimate = .67*z+.19*y+.14*x+.65*box(z-x,11)
        return t,estimate>.5
    raise ValueError(method)


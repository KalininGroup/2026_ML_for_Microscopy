"""One fixed, height-only definition for a visible polished strip.

Input units and grid match Jülich Figure 7. No file access, motion, reference
area or channel selection is used. A clipped strip cannot be a full endpoint.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib

import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class Evidence:
    leveled_nm: np.ndarray
    depression_nm: np.ndarray
    texture_nm: np.ndarray
    background_nm: np.ndarray
    eligible: np.ndarray
    candidate: np.ndarray
    strong: np.ndarray


@dataclass(frozen=True)
class Result:
    visible_accepted: bool
    reason: str
    visible_mask: np.ndarray | None
    censored_edges: tuple[str, ...]
    diagnostics: dict
    field_um: tuple[float, float] = (10.,10.)
    shape: tuple[int,int] = (256,256)

    @property
    def accepted(self):
        """True ONLY for a fully supported, uncropped component."""
        return self.visible_accepted and not self.censored_edges

    @property
    def mask(self):
        return self.visible_mask if self.accepted else None

    @property
    def visible_area_um2(self):
        if self.visible_mask is None:
            return None
        return float(self.visible_mask.mean()*100.)

    @property
    def area_um2(self):
        return self.visible_area_um2 if self.accepted else None

    def summary(self):
        digest = None
        if self.visible_mask is not None:
            digest = hashlib.sha256(self.visible_mask.astype("u1").tobytes()).hexdigest()
        return {
            "method": "visible-polished-strip-14",
            "accepted": self.accepted,
            "visible_accepted": self.visible_accepted,
            "reason": self.reason,
            "censored_edges": list(self.censored_edges),
            "visible_mask_sha256": digest,
            "visible_area_um2": self.visible_area_um2,
            "area_um2": self.area_um2,
            "field_um": list(self.field_um),
            "shape": list(self.shape),
            "diagnostics": dict(self.diagnostics),
        }


def _disk(radius):
    y,x=np.ogrid[-radius:radius+1,-radius:radius+1]
    return x*x+y*y <= radius**2


def detrend_rows(z):
    """Robust line slope from one quarter-line lag. Input is [slow, fast]."""
    lag=z.shape[1]//4
    slope=np.median(z[:, lag:]-z[:, :-lag],axis=1)/lag
    a=z-slope[:,None]*np.arange(z.shape[1])
    return a-np.median(a,axis=1)[:,None]


def evidence(height_nm):
    """Local depression and local vs surrounding high-frequency amplitude."""
    h=np.asarray(height_nm,dtype=float)
    if h.shape!=(256,256) or not np.isfinite(h).all():
        raise ValueError("Expected a finite 256 by 256 height plane")
    level=detrend_rows(h)
    local=ndi.median_filter(level,size=7,mode="reflect")
    depression=np.median(local,axis=1)[:,None]-local
    high=np.abs(level-ndi.median_filter(level,size=(1,7),mode="reflect"))
    texture=ndi.median_filter(high,size=7,mode="reflect")
    scale=ndi.median_filter(np.quantile(texture,.65,axis=1),size=7,mode="reflect")
    eligible=scale[:,None] >= .10
    candidate=eligible & (texture <= .55*scale[:,None]) & (depression >= 0.)
    strong=eligible & (texture <= .35*scale[:,None]) & (depression >= .50)
    return Evidence(level,depression,texture,scale,eligible[:,0],candidate,strong)


def _polish(m):
    # Replicate a crossing at the field edge through the filter's support.
    padded=np.pad(m,12,mode="edge")
    closed=ndi.binary_closing(padded,structure=_disk(3))
    cleaned=ndi.binary_opening(closed,structure=_disk(2))[12:-12,12:-12]
    holes,n=ndi.label(ndi.binary_fill_holes(cleaned)&~cleaned)
    if n:
        keep=np.bincount(holes.ravel())*(10./256)**2 <= .20
        keep[0]=False
        cleaned |= keep[holes]
    return cleaned


def _friction_diagnostic(friction,mask,core):
    """No role in region selection. Compare raw within-row medians only."""
    if friction is None:
        return {"friction_support":"not_supplied"}
    f=np.asarray(friction,dtype=float)
    if f.shape!=mask.shape or not np.isfinite(f).all():
        return {"friction_support":"invalid_input"}
    beyond=~ndi.binary_dilation(mask,structure=_disk(3))
    eligible=(core.sum(axis=1) >= 7) & (beyond.sum(axis=1) >= 7)
    rows=np.flatnonzero(eligible)
    if not len(rows):
        return {"friction_support":"no_common_row","friction_rows":0}
    delta=np.array([np.median(f[i,core[i]])-np.median(f[i,beyond[i]]) for i in rows])
    return {
        "friction_support":"descriptive_only",
        "friction_rows":int(len(rows)),
        "friction_row_median_delta_native":float(np.median(delta)),
        "friction_row_iqr_native":[float(v) for v in np.quantile(delta,[.25,.75])],
        "friction_rows_negative_fraction":float(np.mean(delta < 0)),
    }


def segment_overview(height_nm, friction=None, field_um=(10.,10.)):
    """Return a visible-region decision. Never infer material outside the raster."""
    if tuple(field_um)!=(10.,10.):
        raise ValueError("Locked rule applies only to a 10 by 10 µm field")
    h=np.asarray(height_nm,dtype=float)
    if h.shape!=(256,256):
        raise ValueError("Locked rule applies only to 256 by 256 samples")
    details={}

    def refuse(reason):
        return Result(False,reason,None,(),details)

    if not np.isfinite(h).all():
        return refuse("nonfinite_height")
    e=evidence(h)
    details["informative_rows"]=int(e.eligible.sum())
    parts,count=ndi.label(_polish(e.candidate),structure=np.ones((3,3),bool))
    if count==0:
        return refuse("no_component")
    sizes=np.bincount(parts.ravel())[1:]
    order=np.argsort(-sizes,kind="stable")
    biggest=sizes[order[0]]
    ratio=float(sizes[order[1]]/biggest) if count>1 else 0.
    details["rival_ratio"]=ratio
    if biggest*(10./256)**2 < .70:
        return refuse("no_large_region")
    if biggest >= .45*h.size:
        return refuse("reference_not_dominant")
    if ratio >= .45:
        return refuse("competing_regions")
    m=parts==order[0]+1
    core=ndi.binary_erosion(m,structure=_disk(3))
    if not core.any():
        return refuse("unresolved_interior")
    fraction=float(e.strong[core].mean())
    drop=float(np.median(e.depression_nm[core]))
    details.update(interior_strong_fraction=fraction,interior_depression_nm=drop,
                   interior_texture_nm=float(np.median(e.texture_nm[core])))
    if fraction < .25 or drop < .50:
        return refuse("weak_interior")
    # Pixel indices 0..3 are within three cells of a boundary. These labels
    # use lower-origin display: increasing columns right, increasing rows up.
    boundary_bands={"left":m[:,:4],"right":m[:,-4:],"bottom":m[:4,:],"top":m[-4:,:]}
    edges=tuple(side for side,band in boundary_bands.items() if band.any())
    details.update(
        touching_pixels={name:int(side.sum()) for name,side in
                         (("left",m[:,0]),("right",m[:,-1]),("bottom",m[0]),("top",m[-1]))},
        eroded_visible_area_um2=float(ndi.binary_erosion(m).mean()*100.),
        dilated_visible_area_um2=float(ndi.binary_dilation(m).mean()*100.),
    )
    details.update(_friction_diagnostic(friction,m,core))
    m.setflags(write=False)
    return Result(True,"visible_only_censored" if edges else "ok",m,edges,details)

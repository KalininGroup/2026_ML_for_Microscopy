"""Original local change features. No trained decision is made in this file."""
import numpy as np
from scipy.ndimage import gaussian_filter

def _tiles(z,trim,edge):
    interior=z[...,trim:-trim,trim:-trim]
    return interior.reshape(*z.shape[:-2],7,edge,7,edge).swapaxes(-2,-3).reshape(*z.shape[:-2],49,edge*edge)


def predictors(features,information,readouts,phase,registration,localized):
    """Return [batch, 49, 104] predictors. All inputs are observation-derived."""
    f=features
    tile=_tiles(f,2,4)
    moves=tile[:,:7]
    noise=tile[:,7:]
    parts=[np.abs(moves).max(-1),np.abs(moves.mean(-1)),moves.std(-1),
           noise.mean(-1),noise.max(-1)]
    for sd in (1.25,2.75):
        smoothed=gaussian_filter(f[:,:4],(0,0,sd,sd),mode="wrap")
        z=_tiles(smoothed,2,4)
        parts.extend([np.abs(z).max(-1),np.abs(z.mean(-1))])
    local=np.concatenate(parts,axis=1).transpose(0,2,1)
    shape=local.shape[:2]
    global_max=np.broadcast_to(local.max(1)[:,None,:],local.shape)
    log_info=np.broadcast_to(np.log(information)[:,None,None],shape+(1,))
    # Registration improvement, explained fraction, both local gains and signed-amplitude magnitude.
    diagnostics=[registration["improvement"],registration["explained"],localized["step_gain"],
                 localized["ramp_gain"],localized["amplitude"]]
    logs=np.stack([np.log1p(np.abs(q)) for q in diagnostics],axis=1)
    field_stats=np.broadcast_to(logs[:,None,:],shape+(5,))
    # Tile centres in the original 128-square coordinate convention.
    centers=np.indices((7,7)).reshape(2,49)*16+15.5
    center=localized["center"].T[:,:,None]
    diff=np.abs((centers[:,None,:]-center+64)%128-64)
    offset=np.sqrt(np.sum((diff/localized["sigma"].T[:,:,None].clip(3,35))**2,axis=0))
    # Measured adjustment of this exact routed map against the all-pair map.
    change=_tiles(phase-readouts[:,-1],8,16)
    correction=np.stack([np.abs(change).max(-1),np.abs(change.mean(-1)),change.std(-1)],axis=-1)
    result=np.concatenate([local,global_max,log_info,field_stats,offset[:,:,None],correction],axis=2).astype("f4")
    if result.shape!=shape+(104,) or not np.isfinite(result).all():
        raise ValueError("Error-score features are invalid.")
    return result

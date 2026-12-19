"""Shared figure style. Categorical hues are used in a fixed order and tied to an entity, never to a rank."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C=dict(blue="#257de0",orange="#f47230",aqua="#00b894",yellow="#f2a600",magenta="#ee7fac",green="#008a17",violet="#6a4ce2",red="#ec4647",ink="#191919",ink2="#666666",grid="#e7e7e7",axis="#c2c2c2")
plt.rcParams.update({"figure.dpi":110,"savefig.dpi":170,"savefig.bbox":"tight","font.family":"sans-serif","font.sans-serif":["Helvetica Neue","Arial","DejaVu Sans"],"font.size":10,
 "axes.titlesize":10.5,"axes.titleweight":"bold","axes.titlelocation":"left","axes.edgecolor":C["axis"],"axes.labelcolor":C["ink2"],"text.color":C["ink"],"xtick.color":C["ink2"],"ytick.color":C["ink2"],
 "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":C["grid"],"grid.linewidth":.7,"axes.axisbelow":True,"lines.linewidth":2,"lines.markersize":6,"legend.frameon":False})
def im(ax,a,t="",cmap="gray",lim=None,**k):
    import numpy as np
    lo,hi=lim if lim is not None else np.nanpercentile(a,[.5,99.5]); cm=plt.get_cmap(cmap).copy(); cm.set_bad("#257de0")
    h=ax.imshow(a,cmap=cm,vmin=lo,vmax=hi,interpolation="nearest",**k); ax.set_title(t,fontsize=9); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    return h

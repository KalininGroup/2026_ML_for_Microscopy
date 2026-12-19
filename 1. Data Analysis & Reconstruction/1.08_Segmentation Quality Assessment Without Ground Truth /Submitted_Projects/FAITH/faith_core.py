import numpy as np
from scipy import ndimage as ndi
METRICS=("typical_edge","weak_edges","best_position","two_scales","side_contrast","unsupported_edges","unexplained_image_edges","small_fragments","gap_repair","baseline")
def slices(axis,d,nd):
    # All face arrays share positions 3 .. N-5 for contrast and nudge windows.
    sl=[slice(None)]*nd
    sl[axis]=slice(3+d,None if -3+d==0 else -3+d)
    return tuple(sl)

def make_evidence(raw):
    # Single channel and identical parameters for each modality; isotropic voxel scales.
    raw=raw.astype('float32')
    fine=ndi.gaussian_filter(raw,.75)
    coarse=ndi.gaussian_filter(raw,1.8)
    ridge=np.abs(fine-coarse)
    maps=[]
    for ax in range(raw.ndim):
        a,b=[slice(None)]*raw.ndim,[slice(None)]*raw.ndim;a[ax]=slice(None,-1);b[ax]=slice(1,None);a,b=tuple(a),tuple(b)
        f=np.maximum(np.abs(fine[a]-fine[b]),.5*np.maximum(ridge[a],ridge[b]))
        g=np.abs(coarse[a]-coarse[b])
        # Solid support candidates: upper tail of smoothed strength and a directional maximum.
        q99=float(np.quantile(g.ravel()[::11],.97))
        qc=g[slices(ax,0,raw.ndim)]
        proposal=(qc>q99)&(qc>=g[slices(ax,-1,raw.ndim)])&(qc>=g[slices(ax,1,raw.ndim)])
        scale=max(float(np.median(f.ravel()[::11])),1e-6)
        scaleg=max(float(np.median(g.ravel()[::11])),1e-6)
        maps.append((a,b,f,g,scale,scaleg,proposal))
    return maps

def measure(maps,label):
    n=label.ndim
    # Candidate mask processing independent of every other prediction.
    fg=(label!=0)
    if not fg.any(): return [None]*9+[None]
    closed=ndi.binary_closing(fg,iterations=1,border_value=0)
    additions=closed&~fg
    pairs=[]; twos=[]; sides=[]; bestpos=[]; gaps=[]; explained=0; nc=0
    for ax,(a,b,f,g,s,sg,proposal) in enumerate(maps):
        center=slices(ax,0,n)
        boundary=(label[a]!=label[b])[center]
        # Does a strong image edge have a proposed label boundary within two voxels on this axis?
        hits=ndi.maximum_filter1d((label[a]!=label[b]),5,axis=ax)[center]
        explained+=np.count_nonzero(proposal&hits);nc+=np.count_nonzero(proposal)
        # Gap locations: only newly-filled positive space, not a replacement for class-specific topology.
        patch=(closed[a]!=closed[b])[center]&((additions[a]|additions[b])[center])
        if patch.any():
            v=f[center][patch]
            al=sum(f[slices(ax,d,n)][patch] for d in (-3,-2,2,3))*.25
            gaps.append(np.clip((v-al)/(v+al+s),-1,1))
        if not boundary.any():continue
        def gain(e,scale):
            v=e[center][boundary]
            others=np.stack([e[slices(ax,d,n)][boundary] for d in (-3,-2,2,3)])
            alt=others.mean(0)
            q=np.clip((v-alt)/(v+alt+scale),-1,1)
            return q,v,others
        p,v,o=gain(f,s)
        q,_,_=gain(g,sg)
        pairs.append(p);twos.append(np.minimum(p,q))
        sides.append(q)
        bestpos.append(v>=np.max(o,axis=0))
    if not pairs:return [None]*9+[None]
    p=np.concatenate(pairs)
    # Small, disconnected same-label islands. Threshold expressed in pixel/voxel count, not biological size.
    small=total=0
    for cls in np.unique(label):
        if not cls:continue
        l,k=ndi.label(label==cls,structure=np.ones((3,)*n,dtype=bool))
        counts=np.bincount(l.ravel(),minlength=k+1)[1:]
        small+=int(counts[counts<max(12,3**n)].sum());total+=int(counts.sum())
    # High score means little raw-supported gap fill would help; negative is a reason to inspect.
    gap=-sum(float(np.maximum(g-.12,0).sum()) for g in gaps)/max(1,len(p))
    support=explained/nc if nc else .5
    base=float(.65*p.mean()+.35*np.quantile(p,.2))
    return [float(x) for x in (np.median(p),np.quantile(p,.1),np.concatenate(bestpos).mean(),
            np.concatenate(twos).mean(),np.concatenate(sides).mean(),-(p<-.15).mean(),
            support,-small/max(total,1),gap,base)]

def review(maps,mask,tile=24):
    dims=tuple((n+tile-1)//tile for n in mask.shape)
    counts=np.zeros(int(np.prod(dims)),np.int64)
    merit=np.zeros_like(counts,dtype=float)
    for ax,(a,b,f,g,s,sg,proposal) in enumerate(maps):
        c=slices(ax,0,mask.ndim)
        bb=(mask[a]!=mask[b])[c]
        coords=np.array(np.where(bb))
        if not coords.shape[1]:continue
        v=f[c][bb]
        other=np.mean([f[slices(ax,d,mask.ndim)][bb] for d in (-3,-2,2,3)],axis=0)
        val=(v-other)/(v+other+s)
        coords[ax]+=3
        ix=np.ravel_multi_index(coords//tile,dims)
        counts+=np.bincount(ix,minlength=len(counts))
        merit+=np.bincount(ix,weights=np.maximum(-val-.15,0),minlength=len(counts))
    rank=np.divide(merit,counts,out=np.zeros_like(merit),where=counts>=12)
    keep=np.argsort(-rank,kind='stable')[:5]
    return [dict(origin=[int(v)*tile for v in np.unravel_index(i,dims)],tile=tile,
      score=float(rank[i]),faces=int(counts[i]),check='boundary fits a nearby position better') for i in keep if rank[i]>0]


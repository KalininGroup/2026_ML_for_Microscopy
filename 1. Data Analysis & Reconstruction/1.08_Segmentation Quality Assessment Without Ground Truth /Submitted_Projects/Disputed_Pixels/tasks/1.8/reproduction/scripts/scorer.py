"""Rerank a 3D case when a weak learned lead conflicts with contested boundary evidence."""
import numpy as np
import tifffile
import features

def exclusive_support(image, first, second, planes):
    """Mean normalized fine and broad gradient on the two nonshared boundaries."""
    sums=np.zeros((2,2))
    counts=np.zeros(2,dtype=np.int64)
    with tifffile.TiffFile(image) as raw,tifffile.TiffFile(first) as a,tifffile.TiffFile(second) as b:
        for z in planes:
            _,_,fine,broad=features.image_fields(raw.pages[z].asarray())
            ea,eb=[features.boundary((tf.pages[z].asarray()!=0).astype(np.uint8)) for tf in (a,b)]
            for i,edge in enumerate((ea & ~eb, eb & ~ea)):
                counts[i]+=np.count_nonzero(edge)
                sums[i]+=[g[edge].sum(dtype=np.float64) for g in (fine,broad)]
    return counts,sums/np.maximum(counts[:,None],1)

def revise(data,rec,baseline,learned):
    fixed_rows=baseline[0]; rows=learned[0]
    info=dict(branch='learned',reason='',mean_adjacent_gap='',learned_exclusive_pixels='',fixed_exclusive_pixels='',
              learned_fine='',learned_broad='',fixed_fine='',fixed_broad='')
    if data['dataset']=='sem':
        info['reason']='2D SEM';return learned,info
    threshold=(rows[0]['score']-rows[-1]['score'])/(len(rows)-1)
    info['mean_adjacent_gap']=threshold
    if rows[0]['candidate']==fixed_rows[0]['candidate']:
        info['reason']='same winner';return learned,info
    if learned[2]>=threshold:
        info['reason']='learned gap >= mean gap';return learned,info
    if baseline[2]==0:
        info['reason']='tied fixed leader';return learned,info
    first,second=[rec[3][r[0]['candidate']] for r in (rows,fixed_rows)]
    counts,support=exclusive_support(rec[2],first,second,data['z'])
    info.update(learned_exclusive_pixels=counts[0],fixed_exclusive_pixels=counts[1],
        learned_fine=support[0,0],learned_broad=support[0,1],fixed_fine=support[1,0],fixed_broad=support[1,1])
    if np.all(counts>0) and np.all(support[1]>support[0]):
        info.update(branch='baseline',reason='both exclusive boundary scales favor fixed')
        return baseline,info
    info['reason']='insufficient exclusive boundary support'
    return learned,info

"""Descriptive inspection chosen after viewing the experimental overlays.
Reads only saved reference positions and detections. No score or prediction changes.
"""
from pathlib import Path
import numpy as np, csv, sys, json
from scipy.spatial.distance import cdist
from collections import Counter
import itertools

def load(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def border(xy,h=128,w=128):
    return np.minimum(xy,np.array([w-1.,h-1.])-xy).min(axis=1)
def inspect(root,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    root=Path(root)
    images=load(root/'frames.csv')
    pred=load(root/'predictions.csv')
    sites=load(root/'sites.csv')
    positions=[];frame_rows=[]
    for im in images:
        name=im['image_id']
        s=[q for q in sites if q['image_id']==name]
        xy=lambda seq:np.array([[float(r['x']),float(r['y'])] for r in seq])
        ref=xy(s)
        a,b=[xy([q for q in pred if q['image_id']==name and q['method']==m and q['x']]) for m in ['raw','gaussian']]
        raw,sm=map(lambda p:cdist(p,ref),[a,b])
        # Every reference assignment in these ten frames is unambiguous at 2 px.
        for dist in [raw,sm]:
            if (np.max((dist<=2).sum(0))>1 or np.max((dist<=2).sum(1))>1):
                raise ValueError('Direct independent check requires unique matches')
        m0,m1=[d.min(axis=1)<=2. for d in (raw,sm)]
        ab=cdist(a,b)
        # Verify the link between extras using nearest neighbors in both directions.
        ne=ab.argmin(axis=0)
        extra_both=(~m1)&(~m0[ne])&(ab.min(axis=0)<=2)&(ab.argmin(axis=1)[ne]==np.arange(len(b)))
        if int(extra_both.sum())!=int(im['linked_extras']):raise ValueError('extra links')
        for meth,x,dist,ok in [('raw',a,raw,m0),('gaussian',b,sm,m1)]:
            for j,(pt,edge,matched) in enumerate(zip(x,border(x),ok)):
                positions.append(dict(frame=name,method=meth,index=j,x=pt[0],y=pt[1],
                        distance_to_outer_pixel_center_px=edge,nearest_reference_px=dist[j].min(),
                        matched=int(matched),linked_extra=int(extra_both[j]) if meth=='gaussian' else ''))
        frame_rows.append(dict(frame=name,n_ref=len(ref),raw_found=len(a),smooth_found=len(b),
            smooth_extras=int((~m1).sum()),raw_extras=int((~m0).sum()),linked_extras=int(extra_both.sum()),
            smooth_extra_range_max=float(border(b[~m1]).max()) if (~m1).any() else None,
            smooth_matches_within_two=int((m1 & (border(b)<=2)).sum()),
            nearest_reference_to_border=float(border(ref).min()),
            common_gain_px=(float(im['raw_both_total'])-float(im['smooth_both_total']))/int(im['both']),
            raw_pairs=int(im['raw_edges']),smooth_pairs=int(im['smooth_edges']),pairs=int(im['edges'])))
    counts=[]
    for meth in ('raw','gaussian'):
        group=[q for q in positions if q['method']==meth]
        for width in (.5,1,1.5,2,3,4,6,8,12,16,24,32,48,64):
            cut=[x for x in group if x['distance_to_outer_pixel_center_px']<=width]
            counts.append(dict(method=meth,width_px=width,unmatched=sum(1-x['matched'] for x in cut),
                        matched=sum(x['matched'] for x in cut),n=len(cut)))
    save(out/'per_frame.csv',frame_rows);save(out/'peaks.csv',positions);save(out/'widths.csv',counts)
    return counts

def summary(root,out):
    frames=load(root/'frames.csv')
    byid={r['image_id']:r for r in frames}
    dec=load(root/'decisions.csv')
    z=[]
    for rank in sorted({q['method'] for q in dec}):
        rr=[byid[t['image_id']] for t in dec if t['method']==rank and t['keep']=='1']
        passing=[r for r in rr if float(r['f1'])>=.8]
        severe=[r for r in passing if int(r['edges'])>0 and 3*int(r['smooth_edges'])<=2*int(r['edges'])]
        z.append(dict(rank=rank,accepted=len(rr),passed=len(passing),lost_third_with_pass=len(severe),
              affected_parents=len(set(r['group_id'] for r in severe)),
              available=sum(int(r['smooth_edges']) for r in rr),requested=sum(int(r['edges']) for r in rr),
              accepted_at_level11=sum(r['noise_level']=='noise-11' for r in rr)))
    save(out/'selection.csv',z)
    return z
if __name__=='__main__':
    root=Path(sys.argv[1])
    out=root/'exploration'
    counts=inspect(root/'experimental',out)
    print([x for x in counts if x['width_px']==2])
    print([x for x in summary(root/'ladder',out) if x['rank']=='agreement'])

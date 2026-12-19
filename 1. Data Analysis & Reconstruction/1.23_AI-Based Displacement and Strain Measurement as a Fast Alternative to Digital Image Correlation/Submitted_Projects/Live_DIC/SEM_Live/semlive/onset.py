"""Score independent reviewer annotations against an archived event sequence."""
from pathlib import Path
import argparse
import csv
import json


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def score(timeline,labels):
    # One reviewed feature per run. Unknown timing is censored, never inferred.
    data=read(timeline)
    review=read(labels)
    mapping={r['file']:r for r in review}
    if not data or data[0]['state']!='REFERENCE':
        raise ValueError('Timeline must begin with a reference')
    if len(mapping)!=len(review) or len({d['file'] for d in data})!=len(data):
        raise ValueError('Each filename must be unique')
    if set(mapping)!={r['file'] for r in data}:
        raise ValueError('Include every timeline file exactly once in the review')
    ys=[mapping[d['file']]['new_crack'].strip().lower() for d in data]
    if set(ys)-{'0','1','?'} or ys[0]!='0':
        raise ValueError('Use 0 for no new opening, 1 for visible onset onwards, ? for uncertain views')
    if '1' in ys and '0' in ys[ys.index('1'):]:
        raise ValueError('Score one onset per sequence, use ? for later obscured frames')
    positive=ys.index('1') if '1' in ys else None
    last_negative=max(i for i,s in enumerate(ys) if s=='0')
    def detected(r):
        if r['event'] not in ('POSSIBLE NEW CRACK','PERSISTENT OPENING'):
            return False
        label=mapping[r['file']]
        if label.get('x','')=='' and label.get('y','')=='':
            return True
        x,y,radius=[float(label[k]) for k in ('x','y','radius')]
        return ((float(r['event_x'])-x)**2+(float(r['event_y'])-y)**2)<=radius**2
    alerts=[i for i,d in enumerate(data) if d['event']=='POSSIBLE NEW CRACK']
    valid=[i for i,r in enumerate(data) if ys[i]=='1' and detected(r)]
    found=valid[0] if valid else None
    exact=positive is not None and last_negative==positive-1
    delta=None
    if exact and found is not None:
        a,b=[data[k].get('timestamp_s') for k in (positive,found)]
        if a and b:
            delta=float(b)-float(a)
    return dict(frames=len(data),reviewed=sum(z!='?' for z in ys),first_visible=data[positive]['file'] if positive is not None else None,
                exact_frame_known=exact,first_matching_event=data[found]['file'] if found is not None else None,
                delay_frames=found-positive if exact and found is not None else None,delay_s=delta,
                missed=positive is not None and found is None,
                false_alerts=[data[i]['file'] for i in alerts if ys[i]=='0' or (ys[i]=='1' and not detected(data[i]))],
                unreviewed_alerts=[data[i]['file'] for i in alerts if ys[i]=='?'],
                withheld=sum(r['event']=='INDETERMINATE' for r in data))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('timeline',type=Path)
    p.add_argument('labels',type=Path,help='CSV columns file,new_crack and optional x,y,radius in original reference pixels')
    args=p.parse_args()
    print(json.dumps(score(args.timeline,args.labels),indent=2))

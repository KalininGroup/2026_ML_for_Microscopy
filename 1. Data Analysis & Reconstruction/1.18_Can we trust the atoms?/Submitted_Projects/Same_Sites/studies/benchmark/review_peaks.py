"""Identify raw peaks without any possible shared 2-pixel match in a second detection list."""
from pathlib import Path
import math,csv,argparse
from collections import defaultdict
def flags(raw,processed,radius=2.0):
    """Both sequences use the same (x, y) pixel coordinates. Indexing starts at 0."""
    if not math.isfinite(radius) or radius<=0:raise ValueError('radius must be positive')
    for points in (raw,processed):
        if any(len(p)!=2 or not all(math.isfinite(x) for x in p) for p in points):
            raise ValueError('Invalid coordinate')
    for i,peak in enumerate(raw):
        nearest=min((math.dist(peak,target) for target in processed),default=math.inf)
        if nearest>2*radius:
            yield i,peak,nearest

def scan(path,output,second='gaussian',radius=2.0):
    if second=='raw':raise ValueError('choose a second method')
    registry=defaultdict(dict)
    with path.open(newline='',encoding='utf-8-sig') as file:
        reader=csv.DictReader(file)
        if not {'image_id','method','x','y'}<=set(reader.fieldnames or []):raise ValueError('Missing column')
        for q in reader:
            if q['method'] not in ['raw',second]:continue
            if not q['image_id']:raise ValueError('Missing image ID')
            points=registry[q['image_id']].setdefault(q['method'],[])
            if q['x']==q['y']=='':continue
            points.append((float(q['x']),float(q['y'])))
    if not registry:raise ValueError('No matching images')
    result=[]
    for name,p in registry.items():
        if set(p)!={'raw',second}:raise ValueError('Missing method for '+name)
        for i,(x,y),d in flags(p['raw'],p[second],radius):
            result.append((name,i,x,y,d if math.isfinite(d) else 'no_detections',2*radius))
    with output.open('x',encoding='utf-8',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['image_id','raw_index','x','y','nearest_smoothed_px','cutoff_px'])
        writer.writerows(result)
    return len(registry),len(result)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('input',type=Path);a.add_argument('output',type=Path)
    a.add_argument('--second',default='gaussian')
    a.add_argument('--radius',default=2.,type=float)
    s=a.parse_args()
    n,k=scan(s.input,s.output,s.second,s.radius)
    print(f'{n} frames, {k} raw detections to review')

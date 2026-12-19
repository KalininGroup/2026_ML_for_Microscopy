"""Standard library checks for mini. Report paired deltas in nA and positional errors in px."""
import csv,statistics,os,itertools,sys
def read(f): return list(csv.DictReader(open(f)))
def save(f,rows):
    with open(f,'w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def synth(files):
    stats=[]
    for f in files:
        rows=read(f)
        for method in sorted(set(r['method'] for r in rows)):
            for kind in ['all','clean','decoy','weak','single','missing']:
                sel=[r for r in rows if r['method']==method and (kind=='all' or kind==r['regime'])]
                vis=[r for r in sel if int(r['visible'])]
                miss=[r for r in sel if not int(r['visible'])]
                err=[float(r['error_px']) for r in vis]
                good=[float(r['error_px']) for r in vis if r['accepted']=='1']
                stats.append(dict(file=f,method=method,regime=kind,n=len(vis),median=statistics.median(err) if err else '',
                      mean=statistics.mean(err) if err else '',within4=sum(e<=4 for e in err),
                      visible_accepted=len(good) if method=='fusion' else '',accepted_over4=sum(e>4 for e in good) if method=='fusion' else '',
                      missing=len(miss),false_accept=sum(r['accepted']=='1' for r in miss) if method=='fusion' else ''))
                if (kind=='all' and method in ('raw','assignment','local','rigid','forward','reverse','fusion')) or method=='fusion':
                    print(*stats[-1].values())
    save('synthetic_summary.csv',stats)
def real():
    iv=read('iv.csv')
    spans=[]
    for t in '01':
        rows=[r for r in iv if r['track']==t]
        assert len(rows)==41
        for passed,group in itertools.groupby(rows,key=lambda r:r['usable']):
            items=list(group)
            spans.append(dict(track=t,usable=passed,low=items[-1]['V'],high=items[0]['V'],n=len(items)))
            print(*spans[-1].values())
    save('ranges.csv',spans)
    for r in read('effects.csv'):
        if r['channel']=='trace' and r['mask'] in ('full','same') and r['method']=='fusion' and r['control'] in ('raw','assignment'):
            print(*(r[k] for k in ('mask','track','control','delta','lo','hi','worst_V','worst_track','worst_delta','nonwin_drop_2')))
    for r in read('omissions.csv'):
        if r['channel']=='trace' and r['mask']=='full' and r['track']=='both' and r['high']=='1.9' and r['low']=='1.8':
            print('drop 1.8+1.9',r['control'],r['delta'])
    for r in read('scores.csv'):
        if r['channel']=='trace' and r['track']=='both' and r['mask']=='full': print(r['method'],r['mae'])
    for r in read('landmarks.csv'):
        if r['method'] in ('raw','assignment','fusion'):print(*r.values())
if __name__=='__main__':
    real()
    synth(sys.argv[1:] or ['synthetic.csv'])

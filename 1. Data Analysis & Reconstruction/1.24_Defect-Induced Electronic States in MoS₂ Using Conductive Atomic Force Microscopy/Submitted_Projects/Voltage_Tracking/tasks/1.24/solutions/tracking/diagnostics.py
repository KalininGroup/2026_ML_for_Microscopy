"""Audit fragmentation and error cancellation. No model selection."""
from measure import *
from collections import defaultdict

def run():
    with open('iv.csv') as f:
        iv=list(csv.DictReader(f))
    rows=defaultdict(list)
    for r in iv:
        if r['channel']=='return_fixed':continue
        for i,s in enumerate('ab'):
            if r['y_'+s]:
                rows[int(r['first'])+i,r['channel']].append((int(r['track']),float(r['y_'+s]),float(r['x_'+s]),float(r['signed_strength_'+s])))
    joined=[]
    for scan in range(24,106):
        tr=rows[scan,'trace']
        rt=rows[scan,'return_refit']
        dist=np.full((len(tr),len(rt)+len(tr)),6.)
        for i,j in np.ndindex(len(tr),len(rt)):
            dist[i,j]=np.hypot(tr[i][1]-rt[j][1],tr[i][2]-rt[j][2])
        for i,j in zip(*linear_sum_assignment(dist)):
            if dist[i,j]>=6:continue
            joined.append(dict(scan=scan,trace=tr[i][0],refit=rt[j][0],distance=dist[i,j],same_sign=int(tr[i][3]*rt[j][3]>0)))
    save('segment_check.csv',joined)
    for k,j in sorted(set((r['trace'],r['refit']) for r in joined)):
        rr=[r for r in joined if r['trace']==k and r['refit']==j]
        print('trace',k,'refit',j,len(rr),'within4',sum(r['distance']<=4 for r in rr),'sign agreement',sum(r['same_sign'] for r in rr),'median',np.median([r['distance'] for r in rr]))
    old={(r['first'],r['track']):r for r in read('components.csv') if r['method']=='assignment'}
    details=[]
    for r in iv:
        if r['channel']=='trace' and r['accepted']=='1' and r['legacy']:
            q=old[r['first'],r['legacy']]
            row=dict(V=r['V'],track=r['legacy'])
            for label,record,site in [('auto',r,'disk'),('assignment',q,'current')]:
                for tag,key in [('disk',site),('background','background'),('contrast','contrast')]:
                    row[label+'_'+tag]=float(record[key+'_a'])-float(record[key+'_b'])
            row['delta']=abs(row['auto_contrast'])-abs(row['assignment_contrast'])
            details.append(row)
    details.sort(key=lambda r:-r['delta'])
    save('cancellation.csv',details)
    print(details[0])
    # Same trace observations, conditional on support in both fits.
    with open('links.csv') as f:
        links=list(csv.DictReader(f))
    good={ch:{(r['first'],r['track']) for r in links if r['channel']==ch and r['accepted']=='1'} for ch in ['trace','return_refit']}
    overlap=good['trace']&good['return_refit']
    for ch in ('trace','return_fixed','return_refit'):
        rows=[r for r in links if r['channel']==ch and (r['first'],r['track']) in overlap]
        print(ch,len(rows),{tag:round(float(np.mean([float(r[tag]) for r in rows])),6) for tag in ['auto_loss',*controls]})
if __name__=='__main__':run()

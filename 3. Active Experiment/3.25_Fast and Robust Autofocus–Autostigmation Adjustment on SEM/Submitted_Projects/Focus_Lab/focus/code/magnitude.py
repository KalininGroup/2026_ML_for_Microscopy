from focus_eval import *
from angular import anis
def analyze():
    rows=[]
    for v in VOLS:
        a=anis(read(v)[2:-2,2:-2,2:-2]);h=len(a)//2
        diff=a[h+1]-a[h-1]
        scores=[np.linalg.norm(q,axis=-1)for q in (diff,a[h])]
        outcomes=[]
        for x in scores:
            row=x[h,h];rank=int((x<=row).sum())
            outcomes.extend((float(row),rank,int(rank==1)))
        rows.append([v,DATES[v],len(a)**2,*outcomes])
    with (Path('recomputed_magnitude.csv')).open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['volume','date','pairs','delta_at_expert','rank','hit','single_at_expert','single_rank','single_hit']);w.writerows(rows)
    print('Pair hits',sum(r[5]for r in rows),'single hits',sum(r[8]for r in rows))

from evaluate import *
from twinlitho import geometry,metrics
from time import perf_counter
from selection import parameters
GAIN, CUTOFF = parameters()
def final_plan(net,t,scale):

    a=predict(net,t,scale)
    return np.where(a>=CUTOFF,np.minimum(4,a*GAIN),0.)
if __name__=='__main__':
    ck=torch.load('best.pt',map_location='cpu',weights_only=True)
    print(ck['epoch'],ck['scale'],ck['score'])
    net=UNet();net.load_state_dict(ck['state']);net.eval()
    with open('baseline.csv') as file: rows=list(csv.DictReader(file))
    nominal=TwinLitho(Process(dx=2,dy=-1))
    shifted=TwinLitho(Process(dx=4,dy=0,gain=.87,core=1.35))
    cache={}
    with torch.inference_mode():
        for _ in range(5): final_plan(net,np.zeros((80,80)),ck['scale'])
        for row in rows.copy():
            if row['method']!='Uniform': continue
            split,f,seed=[row[k] for k in ('split','family','seed')]
            t=geometry(f,int(seed))
            if (f,seed) not in cache:
                start=perf_counter();d=final_plan(net,t,ck['scale']);elapsed=1000*(perf_counter()-start)
                assert np.isfinite(d).all() and d.min()>=0 and d.max()<=4
                cache[f,seed]=(d,elapsed)
            d,elapsed=cache[f,seed]
            m=(shifted if split=='Process shift' else nominal).forward(d)>=1
            rows.append(dict(split=split,family=f,seed=seed,method='Selected U-Net',ms=elapsed,mean_dose=d.mean(),**metrics(m,t,.5)))
    assert len(rows)==160 and len(cache)==20
    with open('benchmark.csv','w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows[128:])
    with open('all_scores.csv','w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with open('summary.csv','w',newline='') as file:
        w=csv.writer(file);w.writerow(['split','method','N','IoU','Dice','edge_nm','missing_contours','mean_dose','ms'])
        for split in dict.fromkeys(r['split'] for r in rows):
            for method in dict.fromkeys(r['method'] for r in rows):
                a=[r for r in rows if r['split']==split and r['method']==method]
                def vals(k):return np.array([float(r[k]) for r in a])
                def mean(k):return round(float(np.nanmean(vals(k))),6) if np.isfinite(vals(k)).any() else ''
                out=[split,method,len(a),mean('IoU'),mean('Dice'),mean('edge_nm'),int(np.isnan(vals('edge_nm')).sum()),mean('mean_dose'),mean('ms')]
                w.writerow(out);print(out)
    np.savez_compressed('plans.npz',**{f+'_'+s:d for (f,s),(d,_) in cache.items()})


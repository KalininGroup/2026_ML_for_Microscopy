"""Cross-fitted detector corrections; pilot frames excluded from training."""
from concurrent.futures import ProcessPoolExecutor
exec(open('actual_constrained_test.py').read().split('summary=[];details=[]')[0])
PILOT={53,99}
def fit(k):
 train=[r for r in data if fold[r['frame']]!=k and r['frame'] not in PILOT]
 theta=distortion(train);x=fit_cal(train,theta,its=5)
 print('fold',k,'training',len(train),'x',x.tolist(),'radial',theta[-1],flush=True)
 return dict(fold=k,training_frames=[r['frame'] for r in train],x=x.tolist(),theta=theta.tolist())
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=5) as ex:result=list(ex.map(fit,range(5)))
 Path('batch20/calibrations.json').write_text(json.dumps(result,indent=2))

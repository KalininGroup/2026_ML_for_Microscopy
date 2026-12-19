from anchor_eval import *
from concurrent.futures import ProcessPoolExecutor
def worker(i):
 r=profiles[i];mo=calm[fold.get(i,i%5)];x=np.array(mo['x']);th=np.array(mo['theta']);q=r['q'];p=q+r['beam']-[255.5,-255.5];out=[]
 pert=[('x+',np.array([.003,0,0]),0),('x-',np.array([-.003,0,0]),0),('y+',np.array([0,.003,0]),0),('y-',np.array([0,-.003,0]),0),('shear+',np.array([0,0,.002]),0),('shear-',np.array([0,0,-.002]),0),('radial+',np.zeros(3),.002),('radial-',np.zeros(3),-.002)]
 for label,dx,dr in pert:
  theta=th.copy();theta[-1]+=dr;y=(q+features(q,p)@theta)@mat(x+dx).T
  for seed in SEEDS[:3]:
   z=compare(r,y,seed,('position','anchor_graph'))
   if z:
    for m,v in z.items():out.append(dict(frame=i,method=m,calibration=label,seed=seed,**v))
 return out
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=5) as ex:out=[z for r in ex.map(worker,[53,99,164,568,580]) for z in r]
 write(P/'calibration_stress.csv',out)
 for i in (53,99,164,568,580):
  a=[s for s in out if s['frame']==i and s['method']=='anchor_graph'];print(i,len(a),'A sign',sum(s['delta']>0 for s in a),'A pass',sum(s['score']>=9 and s['gate_A']>=.85 and s['rms_A']<=1.25 and s['positive_folds']>=2 for s in a),'min score',min([s['score'] for s in a],default=0))

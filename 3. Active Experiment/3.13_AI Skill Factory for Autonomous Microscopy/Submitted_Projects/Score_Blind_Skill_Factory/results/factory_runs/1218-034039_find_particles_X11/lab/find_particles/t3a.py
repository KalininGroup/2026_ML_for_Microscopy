import numpy as np, json
from scipy import ndimage as ndi
L='results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/'
z=np.load(L+'e3_seed2.npz', allow_pickle=True)
mt=json.loads(str(z['mt_n1024_t2.0']))
ps=mt['objects']['particles']; cx,cy=mt['centre_nm']; px=mt['px_nm']
a=z['n1024_t2.0']
r=a/ndi.gaussian_filter(a,60)-1
g=ndi.gaussian_filter(r,1.5)
print('noise sigma(1.5)', 1.4826*np.median(np.abs(g-np.median(g))), 'raw', r.std())
X=np.array([[p['x_nm']-cx,p['y_nm']-cy,p['equivalent_diameter_nm']] for p in ps])
best=None
for mir in (1,-1):
  for ang in np.arange(0,360,2.0):
    t=np.deg2rad(ang); c,s=np.cos(t),np.sin(t)
    u=X[:,0]; v=mir*X[:,1]
    xr=c*u-s*v; yr=s*u+c*v
    col=xr/px+512; row=yr/px+512
    ok=(col>=0)&(col<1023)&(row>=0)&(row<1023)&(X[:,2]>25)
    val=g[row[ok].astype(int),col[ok].astype(int)]
    sc=val.mean()
    if best is None or sc<best[0]: best=(sc,mir,ang,ok.sum())
print(best)

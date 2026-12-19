import numpy as np, json
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
L='results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/'
z=np.load(L+'e3_seed2.npz', allow_pickle=True)
mt=json.loads(str(z['mt_n1024_t2.0']))
ps=mt['objects']['particles']; cx,cy=mt['centre_nm']; px=mt['px_nm']
t=np.deg2rad(84.0); c,s=np.cos(t),np.sin(t)
def to_pix(x,y):
    u=x-cx; v=-(y-cy)
    xr=c*u-s*v; yr=s*u+c*v
    return yr/px+512, xr/px+512
a=z['n1024_t2.0']
r=a/ndi.gaussian_filter(a,60)-1
g=ndi.gaussian_filter(r,1.0)
fig,ax=plt.subplots(1,2,figsize=(16,8))
r0,r1,c0,c1=300,600,300,600
for k,(im,title) in enumerate(((g,'smoothed 1px'),(g,'with truth'))):
    ax[k].imshow(im[r0:r1,c0:c1],cmap='gray',vmin=-0.012,vmax=0.012,extent=(c0,c1,r1,r0))
    ax[k].set_title(title)
col={'MgO':'cyan','Au':'yellow','ZnO':'magenta'}
for p in ps:
    row,cc=to_pix(p['x_nm'],p['y_nm'])
    if r0<row<r1 and c0<cc<c1:
        ax[1].add_patch(plt.Circle((cc,row),p['equivalent_diameter_nm']/px/2,fill=False,color=col[p['material']],lw=0.8))
plt.tight_layout(); plt.savefig(L+'t3c.png',dpi=70)

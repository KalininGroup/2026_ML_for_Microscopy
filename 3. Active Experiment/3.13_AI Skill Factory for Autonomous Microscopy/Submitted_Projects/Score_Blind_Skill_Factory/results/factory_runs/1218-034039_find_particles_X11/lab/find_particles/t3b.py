import numpy as np, json
from scipy import ndimage as ndi
L='results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/'
z=np.load(L+'e3_seed2.npz', allow_pickle=True)
mt=json.loads(str(z['mt_n1024_t2.0']))
ps=mt['objects']['particles']; cx,cy=mt['centre_nm']; px=mt['px_nm']
t=np.deg2rad(84.0); c,s=np.cos(t),np.sin(t)
def to_pix(x,y):
    u=x-cx; v=-(y-cy)
    xr=c*u-s*v; yr=s*u+c*v
    return yr/px+512-0.5*0, xr/px+512
for key in ('n1024_t2.0','n1024_t0.5'):
    a=z[key]
    r=a/ndi.gaussian_filter(a,60)-1
    for sg in (1.0,2.0,3.0):
        g=ndi.gaussian_filter(r,sg)
        nz=1.4826*np.median(np.abs(g[100:900,100:900]-np.median(g[100:900,100:900])))
        print(key,'sigma',sg,'noise',nz)
    g=ndi.gaussian_filter(r,2.0)
    nz=1.4826*np.median(np.abs(g[100:900,100:900]-np.median(g[100:900,100:900])))
    rows=[]
    for p in ps:
        row,col=to_pix(p['x_nm'],p['y_nm'])
        if not (40<row<984 and 40<col<984): continue
        # min of g within 2 px
        r0,c0=int(round(row)),int(round(col))
        w=g[r0-2:r0+3,c0-2:c0+3]
        rows.append((p['material'],p['shape'],p['equivalent_diameter_nm'],w.min()/nz))
    import collections
    for mat in ('MgO','Au','ZnO'):
        sel=[q for q in rows if q[0]==mat]
        d=np.array([q[2] for q in sel]); zz=-np.array([q[3] for q in sel])
        for lo,hi in ((0,10),(10,20),(20,40),(40,80),(80,1000)):
            m_=(d>=lo)&(d<hi)
            if m_.sum(): print(' ',mat,'d in',lo,hi,'n',m_.sum(),'median z %.1f'%np.median(zz[m_]),'frac z>5 %.2f'%np.mean(zz[m_]>5))

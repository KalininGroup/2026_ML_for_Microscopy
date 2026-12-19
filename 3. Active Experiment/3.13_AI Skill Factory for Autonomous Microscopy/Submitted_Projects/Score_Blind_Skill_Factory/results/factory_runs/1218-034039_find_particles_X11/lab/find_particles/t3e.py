import numpy as np, json, sys
from scipy import ndimage as ndi
L='results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/'
seed=int(sys.argv[1]) if len(sys.argv)>1 else 2
z=np.load(L+'t3d_seed%d.npz'%seed, allow_pickle=True)
mt=json.loads(str(z['mt']))
ps=mt['objects']['particles']; cx,cy=mt['centre_nm']; px=mt['px_nm']
t=np.deg2rad(84.0); c,s=np.cos(t),np.sin(t)
def to_pix(x,y):
    u=x-cx; v=-(y-cy)
    xr=c*u-s*v; yr=s*u+c*v
    return yr/px+512, xr/px+512
yy,xx=np.mgrid[0:1024,0:1024]
sel=[]
for p in ps:
    row,col=to_pix(p['x_nm'],p['y_nm'])
    if 60<row<964 and 60<col<964 and p['shape']=='cube':
        sel.append((row,col,p['equivalent_diameter_nm'],p['size_nm']['a'],p['beam_direction_uvw']))
print('cubes', len(sel))
for off in z['offs']:
    a=z['img_%d'%int(off)].astype(float)
    r=a/ndi.gaussian_filter(a,60)-1
    g1=ndi.gaussian_filter(r,1.0)
    sig_raw=1.4826*np.median(np.abs(g1[100:900,100:900]-np.median(g1[100:900,100:900])))*2*np.sqrt(np.pi)
    res=[]
    for row,col,d,aa,uvw in sel:
        rad=max(aa/px/2,1.5)
        r0,c0=int(round(row)),int(round(col))
        R=int(rad)+3
        sub=r[r0-R:r0+R+1,c0-R:c0+R+1]
        yy2,xx2=np.mgrid[-R:R+1,-R:R+1]
        rr=np.hypot(yy2+(r0-row),xx2+(c0-col))
        inn=rr<=rad*0.8
        ring=(rr>rad*1.3)&(rr<rad*2.0)
        sg=sub[inn].mean()-sub[ring].mean()
        n=inn.sum()
        res.append((d,aa,-sg/(sig_raw/np.sqrt(n)),-sg))
    res=np.array(res)
    out=[]
    for lo,hi in ((0,20),(20,35),(35,60),(60,100),(100,1000)):
        m_=(res[:,0]>=lo)&(res[:,0]<hi)
        if m_.sum(): out.append('d[%d,%d) n=%d z=%.1f c=%.4f'%(lo,hi,m_.sum(),np.median(res[m_,2]),np.median(res[m_,3])))
    print('defocus offset',off,'sig_raw %.4f'%sig_raw,' | '.join(out))

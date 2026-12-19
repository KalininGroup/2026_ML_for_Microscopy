"""Unit-cell geometry. Uses ONLY the cell metric: no atoms, no space group."""
import itertools, numpy as np
CELL=(11.429,6.597,11.395,90.0,95.75,90.0); ESD=(.004,.002,.004,0,.009,0)
SCALE=0.00583          # 1/Angstrom per pixel (datainfo.txt)
PREC=np.deg2rad(1.0)   # precession semi-angle (datainfo.txt)
LAM=0.025079           # electron wavelength at 200 kV (JEM-F200 nominal voltage), Angstrom
def metric(c):
    a,b,cc=c[:3]; al,be,ga=np.deg2rad(c[3:])
    return np.array([[a*a,a*b*np.cos(ga),a*cc*np.cos(be)],[a*b*np.cos(ga),b*b,b*cc*np.cos(al)],[a*cc*np.cos(be),b*cc*np.cos(al),cc*cc]])
def Bmat(c):
    """q = B h in a crystal Cartesian frame (Busing-Levy style via Cholesky of G*)."""
    return np.linalg.cholesky(np.linalg.inv(metric(c))).T
def hkls(c,dmin):
    B=Bmat(c); m=[int(np.ceil(x/dmin)) for x in c[:3]]
    H=np.array([h for h in itertools.product(*[range(-k,k+1) for k in m]) if any(h)])
    g=np.linalg.norm(H@B.T,axis=1); k=g<1/dmin
    return H[k],g[k]
def pseudo_operators(c,tol=0.005):
    """Proper integer operators M (h'=M h) that keep |h|* within relative tol. Returns (M, max relative change of |g|)."""
    Gs=np.linalg.inv(metric(c)); out=[]
    H,g=hkls(c,1.0)
    for e in itertools.product((-1,0,1),repeat=9):
        M=np.array(e).reshape(3,3)
        if round(np.linalg.det(M))!=1: continue
        D=M.T@Gs@M
        if np.abs(D-Gs).max()>3*tol*Gs.max(): continue
        g2=np.sqrt(np.einsum('ij,jk,ik->i',H@M.T,Gs,H@M.T)); r=np.abs(g2/g-1).max()
        if r<tol: out.append((M,r))
    return out
OPS=[np.eye(3,dtype=int),np.diag([-1,1,-1]),np.array([[0,0,1],[0,-1,0],[1,0,0]]),np.array([[0,0,-1],[0,-1,0],[-1,0,0]])]
SWAP=OPS[2]            # (h,k,l)->(l,-k,h)
def canon(H):
    """Asymmetric unit for Laue 2/m (the point symmetry of the monoclinic METRIC): k>=0, l>=0 (h>=0 if l=0)."""
    H=np.array(H).copy(); k=H[:,1]<0; H[k]*=-1      # Friedel
    f=(H[:,2]<0)|((H[:,2]==0)&(H[:,0]<0)); H[f]*=np.array([-1,1,-1]); return H
if __name__=='__main__':
    for M,r in pseudo_operators(CELL): print(M.tolist(),'max |dg/g| = %.5f'%r)
    # exact operators of the monoclinic metric give r~0

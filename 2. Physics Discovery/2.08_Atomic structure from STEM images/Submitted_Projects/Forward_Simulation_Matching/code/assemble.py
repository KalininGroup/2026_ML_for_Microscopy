import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, warnings; warnings.filterwarnings('ignore')
from pymatgen.analysis.local_env import CovalentRadius
from stemsim import Z, parse_answer
RC=CovalentRadius.radius
def angle(u,v): return np.degrees(np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v),-1,1)))
def z_template_A(T,scale=1.0):
    return (T.fr[:,2]-T.fr[:,2].mean())*T.L[2]*scale
def z_bond_refine(T,m,Mnew,mu=0.05,tol=1.25,wscale=1.0,zT_scale=1.0):
    """Adjust heights (Å) so bond lengths follow covalent-radius ratios; xy fixed by the image lattice Mnew (2x2 rows a,b, Å)."""
    g=np.deg2rad(T.A[2]); MT=np.array([[T.L[0],0],[T.L[1]*np.cos(g),T.L[1]*np.sin(g)]])
    n=len(T.els); zT=(T.fr[:,2]-T.fr[:,2].mean())*T.L[2]
    rows=[];rhs=[]
    for i in range(n):
        for j in range(n):
            for si in (-1,0,1):
                for sj in (-1,0,1):
                    if i==j and si==0 and sj==0: continue
                    if j<i or (i==j and (si,sj)<(0,0)): continue
                    df=T.fr[j,:2]-T.fr[i,:2]+np.array([si,sj]); dxyT=np.linalg.norm(df@MT); dz=zT[j]-zT[i]; d=np.hypot(dxyT,dz)
                    rT=RC[T.els[i]]+RC[T.els[j]]
                    if d>tol*rT or d<0.5: continue
                    rN=RC[m[T.els[i]]]+RC[m[T.els[j]]]; dN=d*rN/rT
                    rho=np.linalg.norm(df@Mnew); dzt=np.sign(dz)*np.sqrt(max(dN**2-rho**2,0.0)) if abs(dz)>0.05 else 0.0
                    row=np.zeros(n); row[j]+=1; row[i]-=1; rows.append(row); rhs.append(dzt)
    if not rows: return zT*zT_scale
    A=np.array(rows); b=np.array(rhs)
    A2=np.vstack([A,np.sqrt(mu)*np.eye(n)]); b2=np.concatenate([b,np.sqrt(mu)*zT*zT_scale])
    z=np.linalg.lstsq(A2,b2,rcond=None)[0]; return z-z.mean()
def assemble(T,m,a,b,zmode='copy',flipmode='cross',**kw):
    cross=a[0]*b[1]-a[1]*b[0]; M=np.array([a,b])
    if zmode=='copy': zA=z_template_A(T)
    elif zmode=='scale': 
        s=np.sqrt(abs(cross)/T.area); zA=z_template_A(T,s**kw.get('p',1.0))
    elif zmode=='bond': zA=z_bond_refine(T,m,M,**kw)
    flip={'cross':cross<0,'never':False,'always':True,'inv':cross>0}[flipmode]
    if flip: zA=-zA
    gam=angle(a,b); gam_out=T.g if abs(gam-T.g)<1.5 else gam; c=T.L[2]
    els=[m[s] for s in T.els]; fr=np.column_stack([T.fr[:,0],T.fr[:,1],0.5+zA/c])
    return dict(L=[np.linalg.norm(a),np.linalg.norm(b),c],A=[90,90,gam_out],els=els,fr=fr)

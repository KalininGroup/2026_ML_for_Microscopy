"""Re-implementation of atomvision STEMConv.simulate_surface (numpy only) for calibration/fitting."""
import numpy as np, re
from scipy.interpolate import interp1d
Z={}
_el="H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn".split()
for i,e in enumerate(_el): Z[e]=i+1
def lattice_matrix(a,b,c,al,be,ga):
    al,be,ga=np.deg2rad([al,be,ga])
    cosg_s=(np.cos(al)*np.cos(be)-np.cos(ga))/(np.sin(al)*np.sin(be)); gs=np.arccos(cosg_s)
    return np.array([[a*np.sin(be),0,a*np.cos(be)],[-b*np.sin(al)*np.cos(gs),b*np.sin(al)*np.sin(gs),b*np.cos(al)],[0,0,c]])
def parse_answer(ans):
    body=ans.split('. The miller')[0].strip().split('\n')
    L=[float(x) for x in body[0].split()]; A=[float(x) for x in body[1].split()]
    els=[];fr=[]
    for l in body[2:]:
        p=l.split(); els.append(p[0]); fr.append([float(x) for x in p[1:4]])
    return L,A,els,np.array(fr)
def gauss(x,s): return np.exp(-0.5*(x/s)**2)            # jarvis.core.utils.gaussian (assumed: see check below)
def lor2(x,g): return (g**2)/(x**2+g**2)                  # jarvis lorentzian2 (assumed)
def render(a,b,gamma,els,frac,px=0.05,n=256,power=1.7,gw=0.5,lw=0.5,ratio=0.5,nbins=100,eps=0.6,gfun=None,lfun=None,rot=0.0,shift=(0,0)):
    gfun=gfun or gauss; lfun=lfun or lor2
    cell=np.array([a,b]); view=px*(n-1)
    cells=((view//cell)+1).astype(int)
    M=lattice_matrix(a,b,10,90,90,gamma)[:2,:2]
    nn=(3*cells[0],3*cells[1])
    ii,jj=np.meshgrid(np.arange(nn[0]),np.arange(nn[1]),indexing='ij')
    org=np.stack([ii.ravel(),jj.ravel()],1)@M            # cell origins
    base=frac[:,:2]@M
    pos=(org[:,None,:]+base[None,:,:]).reshape(-1,2)
    nums=np.tile(np.array([Z[e] for e in els]),len(org))
    pos=pos-pos.mean(0)
    if rot!=0:
        th=np.radians(rot); R_=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); pos=pos@R_
    pos=pos+view/2+np.array(shift)
    inv=(pos[:,0]>-eps)&(pos[:,0]<view+eps)&(pos[:,1]>-eps)&(pos[:,1]<view+eps)
    pos=pos[inv];nums=nums[inv]
    x=np.fft.fftfreq(n)*n*px; r=np.sqrt(x[:,None]**2+x[None]**2)
    xx=np.linspace(0,4*lw,nbins); prof=gfun(xx,gw)+ratio*lfun(xx,lw); prof/=prof.max()
    intensity=interp1d(xx,prof,fill_value=0,bounds_error=False)(r)
    margin=int(np.ceil(5/px)); intensity=np.fft.fftshift(intensity); intensity=np.pad(intensity,(margin,margin)); intensity=np.fft.fftshift(intensity)
    arr=np.zeros(intensity.shape)
    ap=pos/px+margin
    for z in np.unique(nums):
        p=ap[nums==z]; rows=np.floor(p[:,0]).astype(int); cols=np.floor(p[:,1]).astype(int); dr=p[:,0]-rows; dc=p[:,1]-cols; sh=arr.shape
        t=np.zeros_like(arr)
        np.add.at(t,(rows,cols),(1-dr)*(1-dc)); np.add.at(t,((rows+1)%sh[0],cols),dr*(1-dc)); np.add.at(t,(rows,(cols+1)%sh[1]),(1-dr)*dc); np.add.at(t,((rows+1)%sh[0],(cols+1)%sh[1]),dr*dc)
        arr+=t*z**power
    arr=np.fft.ifft2(np.fft.fft2(arr)*np.fft.fft2(intensity)).real
    return arr[margin:-margin,margin:-margin]

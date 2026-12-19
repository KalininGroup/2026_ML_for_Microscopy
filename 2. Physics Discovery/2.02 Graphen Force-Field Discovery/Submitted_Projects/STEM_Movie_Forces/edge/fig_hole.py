"""STEM crop of a real hole with an edge Si next to the relaxed MACE hole models (top view)."""
import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from ase.io import read
from ase.neighborlist import neighbor_list
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
E=np.load('3DStack13-1-exp.npy')[...,0]; raw=np.load('3DStack13-1-coord.npy',allow_pickle=True)[()]
sc=json.load(open('scale.json'))['scale_nm_per_px']

def pick(cfg,a):
    """Same atoms as e9_hole.py (same build, same rules) -> si, near, far indices."""
    from ase.build import graphene
    acc=a/np.sqrt(3); g=graphene(a=a,size=(8,8,1),vacuum=8.0); g.pbc=True
    cen=g.cell[0]/2+g.cell[1]/2
    del g[[k for k in range(len(g)) if np.linalg.norm((g.positions[k]-cen)[:2])<1.76*a]]
    while True:
        i,j=neighbor_list('ij',g,1.2*acc); d=np.bincount(i,minlength=len(g)); bad=np.nonzero(d<2)[0]
        if len(bad)==0: break
        del g[list(bad)]
    i,j=neighbor_list('ij',g,1.2*acc); d=np.bincount(i,minlength=len(g)); P=g.positions; edge=np.nonzero(d==2)[0]
    nbs=lambda k:[int(jj) for ii,jj in zip(i,j) if ii==k]
    if cfg=='edgeSi': cand=[k for k in edge if any(n in edge for n in nbs(k))]
    else: cand=[k for k in range(len(g)) if d[k]==3 and any(n in edge for n in nbs(k))]
    si=min(cand,key=lambda k:(P[k]-cen)[1]**2-(P[k]-cen)[0]); near=[n for n in nbs(si) if n in edge][0]
    far=max(edge,key=lambda k:np.linalg.norm(P[k]-P[si])); return si,near,far,list(edge)

F,I=21,1771; A=raw[sorted(raw)[F]]; x,y=A[I,0],A[I,1]; h=int(round(1.1/sc))   # 2.2 nm box
fig,ax=plt.subplots(1,3,figsize=(18,6.6))
a=ax[0]; im=gaussian_filter(E[F],1.0)[int(x)-h:int(x)+h,int(y)-h:int(y)+h]
a.imshow(im,cmap='gray',extent=[0,2*h*sc,2*h*sc,0]); a.plot((y-int(y)+h)*sc,(x-int(x)+h)*sc,'o',ms=30,mfc='none',mec='#ff7f0e',mew=3)
a.plot([0.15,0.65],[2*h*sc-0.15]*2,color='w',lw=5); a.text(0.4,2*h*sc-0.25,'0.5 nm',color='w',ha='center',fontsize=18)
a.set_xticks([]); a.set_yticks([]); a.set_xlabel(f'STEM, frame {F+1}: Si at a hole edge')
for a,cfg,lab in [(ax[1],'edgeSi','MACE model: Si on the edge'),(ax[2],'innerSi','MACE model: Si one row in')]:
    at=read(f'edge/hole_MACE_{cfg}.xyz'); s0=np.array(at.get_chemical_symbols()); si=int(np.nonzero(s0=='Si')[0][0]); n0=len(at)
    si2,near,far,edge=pick(cfg,json.load(open('edge/e9_MACE.json'))['a']); assert si2==si; edge=[k for k in edge if k!=si]
    cell=at.cell; cen=(cell[0]+cell[1])/2
    big=at.repeat((3,3,1)); big.positions-=cell[0]+cell[1]; big.pbc=False; P=big.positions; s=np.array(big.get_chemical_symbols())
    i,j,d=neighbor_list('ij'+'d',big,2.0)
    for ii,jj,dd in zip(i,j,d):
        if ii<jj and (dd<1.75 or 'Si' in (s[ii],s[jj])): a.plot([P[ii,0],P[jj,0]],[P[ii,1],P[jj,1]],color='0.55',lw=2.5,zorder=1)
    a.scatter(P[s=='C',0],P[s=='C',1],s=110,c='0.25',zorder=2)
    reps=[r*n0 for r in range(9)]
    a.scatter(P[[k+r for k in edge for r in reps],0],P[[k+r for k in edge for r in reps],1],s=110,c='0.6',zorder=3)
    for k,col_,sz in [(near,'#d62728',260),(far,'#1f77b4',260)]: a.scatter(*at.positions[k,:2],s=sz,c=col_,zorder=4)
    a.scatter(P[s=='Si',0],P[s=='Si',1],s=420,c='#ff7f0e',edgecolors='k',zorder=5)
    a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.set_xlabel(lab)
    a.set_xlim(cen[0]-11,cen[0]+11); a.set_ylim(cen[1]-11,cen[1]+11)
    a.plot([cen[0]+4.5,cen[0]+9.5],[cen[1]-9.5]*2,color='k',lw=5,zorder=7,solid_capstyle='butt'); a.text(cen[0]+7,cen[1]-8.6,'0.5 nm',ha='center',fontsize=18,zorder=7,bbox=dict(facecolor='white',edgecolor='none',pad=1))
from matplotlib.lines import Line2D
hd=[Line2D([],[],marker='o',ls='',ms=18,mfc='#ff7f0e',mec='k',label='Si'),Line2D([],[],marker='o',ls='',ms=14,mfc='#d62728',mec='#d62728',label='edge C bonded to Si (kicked / removed)'),
    Line2D([],[],marker='o',ls='',ms=14,mfc='#1f77b4',mec='#1f77b4',label='edge C far from Si (reference)'),Line2D([],[],marker='o',ls='',ms=11,mfc='0.6',mec='0.6',label='other edge C')]
fig.legend(handles=hd,loc='lower center',ncol=4,frameon=False,fontsize=17,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig('edge/g22_hole_models.png',dpi=150,bbox_inches='tight')

from pathlib import Path
import sys
import math
import numpy as np
import h5py
from matplotlib import use
use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Circle,FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap,to_rgb
from plant import DATA

plt.rcParams.update({'font.family':'Arial','mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','svg.fonttype':'path'})
fig=plt.figure(figsize=(7.2,2.73),facecolor='white')
ax=fig.add_axes([0,0,1,1],xlim=(0,16.5),ylim=(0,6.48),aspect='equal')
ax.axis('off')
ink='#231F20'; teal='#007B78'; blue='#0066A5'; mag='#84004C'
def Q(x,y,z=0):
    return np.array([1.35+x+.64*y,1.15-.171*x+.34*y+z])
def poly(v,fc,ec=ink,lw=.7,depth=3,style='-'):
    ax.add_patch(Polygon([Q(*p) for p in v],closed=True,facecolor=fc,edgecolor=ec,lw=lw,zorder=depth,ls=style,joinstyle='round'))
def seg(v,c=ink,lw=.7,ls='-',depth=3):
    x,y=np.array([Q(*p) for p in v]).T
    ax.plot(x,y,lw=lw,color=c,ls=ls,zorder=depth,solid_capstyle='round')
def put(x,y,t,fs=8.4,weight='normal',ha='left'):
    ax.text(x,y,t,fontsize=fs,weight=weight,color='black',ha=ha,va='center',zorder=90)
def bar(a,b,c=ink,lw=.65,style='-',depth=80):
    ax.plot([a[0],b[0]],[a[1],b[1]],color=c,lw=lw,ls=style,zorder=depth)
def ar(a,b,c=ink,how='-|>',ms=8):
    ax.add_patch(FancyArrowPatch(a,b,color=c,linewidth=.8,arrowstyle=how,mutation_scale=ms,shrinkA=0,shrinkB=0,zorder=79))
def sphere(pos,r,color,depth=3,edge=None,material='plastic'):
    u,v=Q(*pos)
    rgb=np.asarray(to_rgb(color))
    dark=tuple(rgb*(.50 if material=='metal' else .66))
    ax.add_patch(Circle((u,v),r,facecolor=dark,edgecolor=edge or dark,lw=.38,zorder=depth))
    for j in reversed(range(1,10)):
        s=j/10
        t=1-s
        c=tuple(np.clip(rgb*(.67+.33*t)+(1-rgb)*(.05+.52*t*t if material=='metal' else .08+.23*t),0,1))
        ax.add_patch(Circle((u-.25*r*(1-s),v+.29*r*(1-s)),r*s,facecolor=c,edgecolor='none',zorder=depth+.001*(10-j)))
    if material=='metal':
        ax.add_patch(Circle((u-.22*r,v+.31*r),.14*r,facecolor='#FFF2B1',edgecolor='none',alpha=.85,zorder=depth+.012))
def dot(p,col,size=8,marker='o',edge='white',z=35):
    u,v=Q(*p)
    ax.scatter([u],[v],c=[col],s=size,marker=marker,edgecolors=edge,linewidths=.38,zorder=z)

L=6.2; D=3.92
def corner(z): return [(0,0,z),(L,0,z),(L,D,z),(0,D,z)]
poly([(0,0,0),(L,0,0),(L,0,-.33),(0,0,-.33)],'#C69533',depth=1)
poly([(L,0,0),(L,D,0),(L,D,-.33),(L,0,-.33)],'#8B5C1C',depth=1)
poly(corner(0),'#E0B14C',depth=1)
p=np.arange(.15,D,.31)
gold=sorted([(float(x),float(y),.017) for j,y in enumerate(p) for x in np.arange(.13+.16*(j%2),L,.34)],key=lambda v:Q(*v)[1],reverse=True)
for k,(_,__,___) in enumerate(gold):
    sphere(gold[k],.174,'#DEA43E',2+k*.013,material='metal')
# Stylized CoPc: ring motifs and Co centre, not crystallographic coordinates.
cx,cy=3.03,1.30; z0=.28
nodes=[]; edges=[]
def node(xy,c,r):
    nodes.append((xy,c,r)); return len(nodes)-1
co=node(np.array([cx,cy]),'#176873',.168)
ncore=[]
for i in range(4):
    ang=i*math.pi/2+.20
    e=np.array([math.cos(ang),math.sin(ang)]); t=np.array([-e[1],e[0]])
    ctr=np.array([cx,cy])
    shape=[(.43,0),(.63,.24),(.94,.21),(1.26,.36),(1.55,.19),(1.55,-.19),(1.26,-.36),(.94,-.21),(.63,-.24)]
    ids=[node(ctr+r*e+w*t,'#204D88' if j==0 else '#4D5865',.097 if j==0 else .086) for j,(r,w) in enumerate(shape)]
    ncore.append(ids[0]); edges.append((co,ids[0]))
    for j,k in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,0),(2,7)]:
        edges.append((ids[j],ids[k]))
    v=ctr+.68*(math.cos(ang+.785)*np.array([1,0])+math.sin(ang+.785)*np.array([0,1]))
    n=node(v,'#204D88',.094)
    edges.append((ids[1],n))
    # Link the four lobes below after all their nitrogens are present.
for a,b in edges:
    pa,pb=nodes[a][0],nodes[b][0]
    seg([(pa[0],pa[1],z0),(pb[0],pb[1],z0)],'#36414D',1.29,depth=9)
for j,(xy,c,r) in enumerate(sorted(nodes,key=lambda v:Q(*v[0],z0)[1],reverse=True)):
    sphere((xy[0],xy[1],z0),r,c,10+j*.014)
for x,y in [(0,0),(L,0),(L,D),(0,D)]:
    seg([(x,y,.02),(x,y,3.50)],'#909FAB',.53,':',17)
# Three planes use measured equilibrium frequency shifts from the cited HDF5;
# normalize each plane independently for illustrative contrast, no legend values.
cm=LinearSegmentedColormap.from_list('plate',['#C07749','#F0CB9D','#EDF3EA','#ACC9D6','#719FBD'])
avec=np.linspace(0,L,50); bvec=np.linspace(0,D,50); X,Y=np.meshgrid(avec,bvec)
with h5py.File(DATA,'r') as f:
    inds=[0,100,400]
    field=[np.asarray(f['FrequencyShift'][::4,::4,j]) for j in inds]
for j,(z,a,zname) in enumerate(zip((.78,1.43,3.38),field,('0','1','4'))):
    ord=22+j*7
    u,v=Q(X,Y,z)
    lo,hi=np.quantile(a,[.025,.985])
    a=np.clip(a,lo,hi)
    ax.contourf(u,v,a,levels=np.linspace(lo,hi,13),cmap=cm,alpha=[.40,.53,.46][j],zorder=ord)
    poly(corner(z),'none',blue,.75,ord+1)
    for xx in (L/4,L/2,3*L/4):
        seg([(xx,0,z),(xx,D,z)],'#5485A2',.38,'-',ord+2)
    for yy in (D/3,2*D/3):
        seg([(0,yy,z),(L,yy,z)],'#5485A2',.38,'-',ord+2)
    for xx,yy in ((.34,.28),(1.45,.92),(2.52,3.25),(4.35,2.3),(5.71,.52),(5.77,3.44)):
        dot((xx,yy,z),blue,9,z=ord+3)
    if j<2:
        for xx,yy in ((2.44,1.47),(2.83,1.45),(2.8,1.83),(3.22,1.39),(3.38,1.84),(3.22,2.18),(2.82,2.24)):
            dot((xx,yy,z),mag,12,marker='D',z=ord+3)
    if j==0:
        poly([(2.21,1.14,z),(3.75,1.14,z),(3.75,2.56,z),(2.21,2.56,z)],'none',teal,1.20,ord+4,'--')
    px,py=Q(L,D,z)
    bar((px,py),(px+.28,py),'#597687',.55)
    put(px+.36,py,r'$z$ = '+zname+' Å',7.4)
# Cantilever and tip, left of the volume to keep data readable.
a0,a1,y0,y1,h=-.70,1.44,.31,.98,4.49
poly([(a0,y0,h),(a1,y0,h),(a1,y0,h-.16),(a0,y0,h-.16)],'#8392A0',depth=55)
poly([(a0,y0,h),(a1,y0,h),(a1,y1,h),(a0,y1,h)],'#CFDEE8',depth=55)
poly([(a1,y0,h),(a1,y1,h),(a1,y1,h-.16),(a1,y0,h-.16)],'#728592',depth=55)
tip=(1.35,.67,3.58)
poly([(1.11,.34,h-.16),(1.44,.34,h-.16),tip],'#7390A4',depth=56)
poly([(1.44,.34,h-.16),(1.44,.91,h-.16),tip],'#A5B7C3',depth=57)
ax.plot(*np.array([Q(*tip),Q(1.6,1.64,3.38)]).T,ls=':',lw=.76,color=ink,zorder=55)
u,v=Q(1.79,.9,3.77)
ar((u,v),(u,v+.50),'black','<->',6)
put(.10,5.39,'Cantilever',8.2)
ar((1.39,5.40),Q(.08,.36,4.49),'black',ms=5)
put(.14,4.02,'Phase + drive',8.1)
ar((1.78,4.02),Q(*tip)+[-.05,.04],'black',ms=5)
put(.23,.35,'CoPc / Au(111)',8.5)
ar((2.15,.38),Q(2.03,1.24,z0),'black',ms=5)
origin=np.array([.50,1.35])
for dv,l in [((.61,-.10),r'$x$'),((.47,.35),r'$y$'),((0,.62),r'$z$')]:
    q=origin+dv; ar(origin,q,'black',ms=7); put(q[0]+.09,q[1]+.04,l,8)
# Right column uses only a compact signal chain and a marker key.
ax.plot([11.28,11.28],[.74,5.50],color='#CAD3D8',lw=.70)
put(13.72,5.31,'From signal to scan',10.5,'bold',ha='center')
for v,h1,h2 in [(4.48,'Read','Phase and drive'),(3.48,'Estimate',r'Kalman estimate of $\mathrm{\Delta}f$'),(2.48,'Adapt','Dwell and sampling positions')]:
    put(13.72,v,h1,9.1,'bold',ha='center'); put(13.72,v-.34,h2,7.8,ha='center')
    if v>2.5: ar((13.72,v-.51),(13.72,v-.77),'black',ms=6)
for v,col,marker,label in [(1.63,blue,'o','Coarse grid'),(1.24,mag,'D','Added samples'),(.85,teal,None,'Drift revisit')]:
    if marker: ax.scatter([11.88],[v],marker=marker,c=[col],s=14,zorder=70)
    else: bar((11.72,v),(12.03,v),col,1.2,'--')
    put(12.27,v,label,7.5)
out=Path(sys.argv[1]); fig.savefig(out,dpi=430,facecolor='white')
fig.savefig(out.with_suffix('.svg'),facecolor='white')

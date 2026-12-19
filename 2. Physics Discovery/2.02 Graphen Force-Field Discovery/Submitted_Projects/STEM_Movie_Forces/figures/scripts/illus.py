import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyArrowPatch
plt.rcParams.update({'font.family':'Liberation Sans','font.size':26})
OR='#e8730c'; BL='#2f5fa8'
a=1.42; t=np.radians(45)
# graphene lattice
A1=np.array([1.5*a, np.sqrt(3)/2*a]); A2=np.array([1.5*a,-np.sqrt(3)/2*a]); B=np.array([a,0])
P=[]
for i in range(-12,13):
    for j in range(-12,13):
        o=i*A1+j*A2; P+= [o,o+B]
P=np.array(P); P=P[(P[:,0]**2/15**2+P[:,1]**2/9**2)<1]
def proj(p,z=0): return np.c_[p[:,0], p[:,1]*np.cos(t)+z]
Q=proj(P)
fig,ax=plt.subplots(figsize=(10,6.6)); ax.set_aspect('equal'); ax.axis('off')
# bonds
from scipy.spatial import cKDTree
pr=cKDTree(P).query_pairs(a*1.05,output_type='ndarray')
R=np.sqrt(P[:,0]**2/15**2+P[:,1]**2/9**2)
for i,j in pr: ax.plot(Q[[i,j],0],Q[[i,j],1],color='#9aa3ad',lw=2.2,zorder=1,alpha=float(np.clip(1.6-1.6*max(R[i],R[j]),0.05,1)))
d=P[:,1]  # depth: back rows smaller/lighter
for q,dd,rr in zip(Q,d,R):
    ax.add_patch(Circle(q,0.30-0.006*dd,color='#4a525c',zorder=2,alpha=float(np.clip(1.6-1.6*rr,0.05,1))))
# placed Si pattern (designed row) at back
def near(x,y): return np.argmin((P[:,0]-x)**2+(P[:,1]-y)**2)
y0=P[near(-5,3.5),1]; cand=np.where(np.abs(P[:,1]-y0)<0.01)[0]; cand=cand[np.argsort(P[cand,0])]; cand=cand[(P[cand,0]>-11.5)&(P[cand,0]<0.5)]; row=list(cand[::2][:3])
for k in row: ax.add_patch(Circle(Q[k],0.52,color=OR,zorder=4,ec='k',lw=1.2))
ax.text(-5.5,Q[row[0],1]+1.0,'Si placed one by one',ha='center',fontsize=24,color=OR,zorder=8,bbox=dict(fc='white',ec='none',alpha=0.85,pad=2))
# moving Si
si=near(3.0,0.0); c=near(P[si,0]+a,P[si,1]) if True else None
nb=np.argsort(np.linalg.norm(P-P[si],axis=1))[1:4]; c=nb[np.argmax(P[nb,0])]
dest=P[si]+2*(P[c]-P[si])  # Si ends up past the C (bond inversion: Si and C swap) -> place ghost at C site
ax.add_patch(Circle(Q[si],0.55,color=OR,zorder=6,ec='k',lw=1.5))
ax.add_patch(Circle(Q[c],0.55,fill=False,ec=OR,lw=3,ls='--',zorder=6))
ax.add_patch(FancyArrowPatch(Q[si]+[0.0,0.65],Q[c]+[-0.15,0.75],connectionstyle='arc3,rad=-0.6',arrowstyle='-|>',mutation_scale=30,lw=3.5,color=OR,zorder=7))
ax.text(Q[si,0]-0.9,Q[si,1]-1.5,'Si',ha='center',fontsize=28,fontweight='bold',color=OR,zorder=9,bbox=dict(fc='white',ec='none',alpha=0.9,pad=1))
# beam cone onto the C next to Si
top=np.array([Q[c,0]+0.0,Q[c,1]+8.0])
for k,al in enumerate(np.linspace(0.05,0.32,12)):
    w=1.1*(1-k/12)+0.1
    ax.add_patch(Polygon([[top[0]-w,top[1]],[top[0]+w,top[1]],[Q[c,0]+0.12,Q[c,1]],[Q[c,0]-0.12,Q[c,1]]],color=BL,alpha=0.05,lw=0,zorder=5))
ax.add_patch(Circle(Q[c],0.75,color=BL,alpha=0.35,zorder=5))
ax.text(top[0]+1.3,top[1]-0.4,'electron beam',fontsize=24,color=BL,va='top',zorder=8,bbox=dict(fc='white',ec='none',alpha=0.85,pad=2))
ax.text(top[0]-1.0,top[1]-0.3,r'$e^-$',fontsize=30,color=BL,ha='right',va='top',fontweight='bold')
ax.set_xlim(-15,15); ax.set_ylim(-7,top[1]+0.3)
plt.tight_layout(pad=0); plt.savefig('v2_illus.png',dpi=140,facecolor='white',bbox_inches='tight',pad_inches=0.05); plt.close()

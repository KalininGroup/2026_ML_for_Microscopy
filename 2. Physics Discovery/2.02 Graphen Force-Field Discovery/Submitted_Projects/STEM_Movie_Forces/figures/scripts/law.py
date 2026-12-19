import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
plt.rcParams.update({'font.family':'Liberation Sans','font.size':28,'axes.linewidth':1.5})
OR='#e8730c'; GR='#8a8f98'; BL='#2f5fa8'
def morse(r,D,al,r0,E0): return D*(1-np.exp(-al*(r-r0)))**2+E0
def fit(r,E):
    r=np.array(r); E=np.array(E); p,_=curve_fit(morse,r,E,p0=[5,1.5,r[np.argmin(E)],0],maxfev=50000); return p
V=json.load(open('../g22_v1_results.json'))['U_r']
fig,a=plt.subplots(figsize=(8.6,7.2))
for b,col,lab in [('sic',OR,'Si–C'),('cc','#333333','C–C')]:
    for m,mk in [('MACE-MP-0','o'),('CHGNet','s')]:
        r=np.array(V[m]['rs_'+b]); E=np.array(V[m]['E_'+b]); p=fit(r,E); E=E-p[3]
        a.plot(r,E,mk,ms=11,mfc='white',mec=col,mew=2.5)
        rr=np.linspace(r.min(),r.max(),200); a.plot(rr,morse(rr,*p[:3],0),color=col,lw=4,alpha=0.85)
a.text(1.33,2.25,'C–C\nr₀ 1.43 Å\nk 37 eV/Å²',fontsize=26,color='#333333',va='top')
a.text(2.15,0.62,'Si–C\nr₀ 1.79 Å\nk 24 eV/Å²',fontsize=26,color=OR,va='top',fontweight='bold')
a.plot([],[],'o',ms=12,mfc='white',mec='0.3',mew=2.5,label='MACE'); a.plot([],[],'s',ms=12,mfc='white',mec='0.3',mew=2.5,label='CHGNet')
a.legend(frameon=False,fontsize=26,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,handletextpad=0.3,columnspacing=1.5)
a.set_xlim(1.15,2.45); a.set_ylim(-0.08,2.5); a.set_xlabel('Bond length r (Å)'); a.set_ylabel('Energy U(r) (eV)')
for k in ['right','top']: a.spines[k].set_visible(False)
plt.tight_layout(); plt.savefig('v2_law.png',dpi=130,facecolor='white',bbox_inches='tight'); plt.close()
# by site (MACE)
d=json.load(open('../env/env_MACE.json')); h=json.load(open('../env/envH_MACE.json'))
cur=[(d['lattice Si-C3']['law_SiC'],BL,'-','Lattice','k 22'),(d['3-fold Si one row from a hole']['law_SiC'],OR,'-','Next to a bare hole','k 12'),(h['3-fold Si one row from a hole']['law_SiC'],OR,'--','Next to an H-edged hole','k 17')]
fig,a=plt.subplots(figsize=(8.6,7.2))
for L,c,ls,lab,kk in cur:
    r=np.array(L['rs']); E=np.array(L['E']); p=fit(r,E); rr=np.linspace(r.min(),r.max(),200)
    a.plot(rr,morse(rr,*p[:3],0),color=c,ls=ls,lw=4.5,label=f'{lab}  ({kk})')
a.set_xlim(1.5,2.45); a.set_ylim(-0.05,1.6); a.set_xlabel('Si–C bond length r (Å)'); a.set_ylabel('Energy U(r) (eV)')
a.legend(frameon=False,fontsize=23,loc='lower left',bbox_to_anchor=(-0.02,1.0),handlelength=1.6,ncol=1,labelspacing=0.25)
for k in ['right','top']: a.spines[k].set_visible(False)
plt.tight_layout(); plt.savefig('v2_law_sites.png',dpi=130,facecolor='white',bbox_inches='tight'); plt.close()

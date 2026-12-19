import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
g=json.load(open('geometry.json')); PX=0.157
cc=np.load('cc_px.npy')*PX; sic=np.load('sic_px.npy')*PX
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
b=np.arange(0.9,2.3,0.025)
ax[0].hist(cc,b,density=True,alpha=.55,color='#4C72B0',label=f'STEM C–C (n={len(cc):,})')
ax[0].hist(sic,b,density=True,alpha=.6,color='#DD8452',label=f'STEM heavy-atom–C (n={len(sic):,})')
for x,s,c in [(g['dCC_pristine_A'],'MACE C–C',  '#4C72B0'),
              (g['dSiC_projected_A'][0],'MACE Si–C projected (buckled)','#C44E52'),
              (g['dSiC_flat_A'][0],'MACE Si–C if flat','#8C8C8C'),
              (g['dSiC_3D_A'][0],'MACE Si–C 3D','#55A868')]:
    ax[0].axvline(x,color=c,ls='--',lw=1.6,label=f'{s}: {x:.2f} Å')
ax[0].set_xlabel('projected nearest-neighbour distance (Å), 0.157 Å/px'); ax[0].set_ylabel('density')
ax[0].legend(fontsize=7.5,frameon=False); ax[0].set_title('STEM data vs MACE-MP-0 geometry')
for tag,c,lab in [('SiC','#DD8452','Si (z free)'),('CC','#4C72B0','C in pristine')]:
    r=pd.read_csv(f'scanrelax_{tag}.csv'); e=r.E_eV-r.E_eV.min()
    ax[1].plot(r.shift_A,e,'o-',color=c,label=lab+', relaxed lattice')
    rr=pd.read_csv(f'scan_{tag}.csv'); rr=rr[rr['mode']=='rigid']; e2=rr.E_eV-rr.E_eV.min()
    ax[1].plot(rr.shift_A,e2,'x:',color=c,alpha=.7,label=lab+', rigid lattice')
ax[1].set_ylim(0,2.5); ax[1].set_xlabel('in-plane displacement of the atom along a bond (Å)'); ax[1].set_ylabel('ΔE (eV)')
ax[1].set_title('Confining energy of one atom (MACE-MP-0)'); ax[1].legend(fontsize=7.5,frameon=False)
plt.tight_layout(); plt.savefig('Fig_MACE_vs_STEM.png',dpi=200)
# stiffness
out={}
for tag in ['SiC','CC']:
    r=pd.read_csv(f'scanrelax_{tag}.csv'); x=r.shift_A.values; y=(r.E_eV-r.E_eV.min()).values
    m=np.abs(x)<=0.161; k=2*np.polyfit(x[m],y[m],2)[0]; out[tag+'_k_relaxed_eV_per_A2']=k
print(out); json.dump(out,open('stiffness.json','w'),indent=1)

"""Final interaction-law table and U(r)/F(r) figure from all methods (Morse fits of relaxed bond-stretch scans)."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
V=json.load(open('g22_v1_results.json')); T=json.load(open('tersoff_results.json'))
def morse(r,D,al,r0,E0): return D*(1-np.exp(-al*(r-r0)))**2+E0
def fit(r,E):
    r=np.array(r); E=np.array(E); p,_=curve_fit(morse,r,E,p0=[5,1.5,r[np.argmin(E)],0],maxfev=50000)
    # robust curvature: quadratic fit within +-0.12 A of the minimum
    m=np.abs(r-p[2])<0.17; q=np.polyfit(r[m],E[m],2) if m.sum()>=3 else [np.nan]
    return dict(r0_A=float(p[2]),k_eV_A2=float(2*p[0]*p[1]**2),alpha_1_A=float(p[1]),D_eV=float(p[0]),k_quad=float(2*q[0])), p
S={}
for m in ['MACE-MP-0','CHGNet']:
    u=V['U_r'][m]; S[m]={'Si-C':fit(u['rs_sic'],u['E_sic']),'C-C':fit(u['rs_cc'],u['E_cc'])}
for m in ['Tersoff 1989','Erhart-Albe 2005']:
    S[m]={'Si-C':fit(T[m]['U_SiC']['r'],T[m]['U_SiC']['E']),'C-C':fit(T[m]['U_CC']['r'],T[m]['U_CC']['E'])}
tab={}
for b in ['Si-C','C-C']:
    for m in S:
        f=S[m][b][0]; tab.setdefault(b,{})[m]=dict(r0_A=round(f['r0_A'],3),k_eV_A2=round(f['k_eV_A2'],1),alpha_1_A=round(f['alpha_1_A'],2))
ml=['MACE-MP-0','CHGNet']
summary={b:dict(r0_A=[round(np.mean([S[m][b][0]['r0_A'] for m in ml]),3),round(np.std([S[m][b][0]['r0_A'] for m in ml]),3)],
               k_eV_A2=[round(np.mean([S[m][b][0]['k_eV_A2'] for m in ml]),1),round(np.std([S[m][b][0]['k_eV_A2'] for m in ml]),1)]) for b in ['Si-C','C-C']}
summary['k_ratio_SiC_over_CC']={m:round(S[m]['Si-C'][0]['k_eV_A2']/S[m]['C-C'][0]['k_eV_A2'],2) for m in S}
json.dump(dict(per_method=tab,ml_mean_std=summary,note='Morse fit of a relaxed bond-stretch scan (-0.25..+0.6 A); D is not constrained by this range and is not reported'),open('law_table.json','w'),indent=1)
print(json.dumps(tab,indent=1)); print(json.dumps(summary,indent=1))
# figure
fig,ax=plt.subplots(1,2,figsize=(22,9.5))
cols={'MACE-MP-0':'tab:blue','CHGNet':'tab:orange','Tersoff 1989':'0.45','Erhart-Albe 2005':'0.7'}
for m in S:
    for b,ls in [('Si-C','-'),('C-C','--')]:
        f,p=S[m][b]; r=np.linspace(p[2]-0.25,p[2]+0.55,200); U=morse(r,*p[:3],0); F=-np.gradient(U,r)
        lab=f'{m} {b}' if m in ml else (f'{m} {b}')
        ax[0].plot(r,U,ls,color=cols[m],lw=3.5 if m in ml else 2.5,label=lab); ax[1].plot(r,F,ls,color=cols[m],lw=3.5 if m in ml else 2.5)
ax[0].set_xlabel('bond length r (Å)'); ax[0].set_ylabel('U(r) (eV)'); ax[0].set_ylim(-0.05,2.6); ax[0].set_xlim(1.15,2.45); ax[0].set_title('a  Interaction law U(r) (solid Si-C, dashed C-C)')
fig.legend(*ax[0].get_legend_handles_labels(),fontsize=16,frameon=False,loc='lower center',ncol=4)
ax[1].axhline(0,color='0.6'); ax[1].set_xlabel('bond length r (Å)'); ax[1].set_ylabel('F(r) = -dU/dr (eV/Å)'); ax[1].set_xlim(1.15,2.45); ax[1].set_ylim(-9,12); ax[1].set_title('b  Force law F(r)')
sm=summary; txt=(f"ML potentials (mean ± spread):\nSi-C  r0 {sm['Si-C']['r0_A'][0]:.2f} ± {sm['Si-C']['r0_A'][1]:.2f} Å,  k {sm['Si-C']['k_eV_A2'][0]:.0f} ± {sm['Si-C']['k_eV_A2'][1]:.0f} eV/Å²\n"
     f"C-C   r0 {sm['C-C']['r0_A'][0]:.2f} ± {sm['C-C']['r0_A'][1]:.2f} Å,  k {sm['C-C']['k_eV_A2'][0]:.0f} ± {sm['C-C']['k_eV_A2'][1]:.0f} eV/Å²")
ax[1].text(2.43,11.3,txt,fontsize=16,va='top',ha='right',bbox=dict(fc='w',ec='0.7'))
plt.tight_layout(rect=(0,0.1,1,1)); plt.savefig('../figures/g22_law.png',dpi=80)

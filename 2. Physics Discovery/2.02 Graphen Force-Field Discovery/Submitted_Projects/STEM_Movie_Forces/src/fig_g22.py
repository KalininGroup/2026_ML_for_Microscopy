import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
V=json.load(open('g22_v1_results.json')); T=json.load(open('tersoff_results.json')); X=json.load(open('xtb_results.json')); P=json.load(open('a3_profile_3fold.json'))['profile']
D=json.load(open('a2.json'))['Si-C projected / C-C, 3-fold Si']
M={'MACE-MP-0':dict(ratio=V['bonds'][0]['ratio_model'],prof=V['profile']['MACE-MP-0']['3-fold'],c='tab:blue',ls='-'),
   'CHGNet':dict(ratio=V['bonds'][2]['ratio_model'],prof=V['profile']['CHGNet']['3-fold'],c='tab:orange',ls='-'),
   'GFN2-xTB':dict(ratio=X['3-fold']['ratio_proj'],prof=X['3-fold']['profile'],c='tab:green',ls='--'),
   'Tersoff 1989':dict(ratio=T['Tersoff 1989']['3-fold']['ratio_proj'],prof=T['Tersoff 1989']['3-fold']['profile'],c='0.45',ls=':'),
   'Erhart-Albe 2005':dict(ratio=T['Erhart-Albe 2005']['3-fold']['ratio_proj'],prof=T['Erhart-Albe 2005']['3-fold']['profile'],c='0.7',ls=':')}
fig,ax=plt.subplots(1,3,figsize=(28,8.5))
# a ratio
names=['STEM']+list(M); vals=[D['median']]+[m['ratio'] for m in M.values()]; cols=['k']+[m['c'] for m in M.values()]
ax[0].bar(range(len(names)),vals,color=cols,width=0.65); ax[0].errorbar([0],[D['median']],yerr=[np.hypot(D['sem'],0.01)],fmt='none',ecolor='tab:red',capsize=10,lw=3)
ax[0].axhspan(D['median']-np.hypot(D['sem'],0.01),D['median']+np.hypot(D['sem'],0.01),color='tab:red',alpha=0.12)
for i,v in enumerate(vals): ax[0].text(i,v+0.004,f'{v:.3f}',ha='center',fontsize=17)
ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(['STEM','MACE','CHGNet','xTB','Tersoff','Erhart-\nAlbe'],fontsize=18); ax[0].set_ylim(1.0,1.18)
ax[0].set_ylabel('Si-C / C-C, seen from above'); ax[0].set_title('a  3-fold Si: bond ratio (red band = data ± error)')
# b profile
lab=[p['r_from_Si_in_CC'] for p in P][1:6]; x=np.arange(len(lab)); dp=np.array([p['median'] for p in P][1:6]); ds=np.hypot(np.array([p['sem'] for p in P][1:6]),0.01)
ax[1].errorbar(x,(dp-1)*100,yerr=ds*100,fmt='ko',ms=12,capsize=6,lw=3,label='STEM (± stat. + 1% imaging)',zorder=5)
for n,m in M.items(): ax[1].plot(x,(np.array(m['prof'],dtype=float)[1:6]-1)*100,ls=m['ls'],marker='s',lw=3,ms=9,color=m['c'],label=n)
ax[1].axhline(0,color='0.6'); ax[1].set_xticks(x); ax[1].set_xticklabels(lab); ax[1].set_xlabel('distance from Si (C-C bond lengths)'); ax[1].set_ylabel('C-C bond change, seen from above (%)')
ax[1].set_title('b  Strain around 3-fold Si'); ax[1].legend(fontsize=14,frameon=False,loc='lower right',ncol=2); ax[1].set_ylim(-6.5,4)
# c U(r)
for n,c in [('MACE-MP-0','tab:blue'),('CHGNet','tab:orange')]:
    u=V['U_r'][n]; ax[2].plot(u['rs_sic'],u['E_sic'],'o-',color=c,lw=3,ms=8,label=f'{n} Si-C'); ax[2].plot(u['rs_cc'],u['E_cc'],'s--',color=c,lw=2.5,ms=7,label=f'{n} C-C')
for n,c in [('Tersoff 1989','0.45'),('Erhart-Albe 2005','0.7')]:
    u=T[n]['U_SiC']; ax[2].plot(u['r'],u['E'],':',color=c,lw=3,label=f'{n} Si-C')
ax[2].set_xlabel('bond length r (Å)'); ax[2].set_ylabel('U(r) (eV)'); ax[2].set_title('c  U(r): one bond stretched, rest relaxed'); ax[2].legend(fontsize=14,frameon=False,loc='upper left'); ax[2].set_ylim(-0.1,3)
plt.tight_layout(); plt.savefig('../figures/g22_methods_vs_data.png',dpi=80)

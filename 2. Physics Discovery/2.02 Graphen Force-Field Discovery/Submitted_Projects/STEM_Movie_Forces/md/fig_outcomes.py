import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':22})
R=json.load(open('g22_v3_results.json'))
cmap={'returns':'0.75','Si-C bond inversion':'tab:red','C adatom / Si-C4':'tab:orange','C ejected':'k'}
fig,ax=plt.subplots(figsize=(12,8.2))
for y,lab in enumerate(['kick down','kick up (Si side)']):
    for r in [k for k in R['kicks'] if k['direction']==lab]: ax.scatter(r['E_eV'],y,s=520,color=cmap[r['outcome']],edgecolor='k',zorder=3)
ax.axvline(14.625,color='tab:red',ls='--',lw=3); ax.text(14.7,1.42,'DFT inversion\n14.6 eV',color='tab:red',fontsize=18,va='top')
ax.axvline(16.875,color='k',ls=':',lw=3); ax.text(16.95,1.42,'DFT knock-on\n16.9 eV',fontsize=18,va='top')
ax.axvline(R['Emax_100keV']['C'],color='tab:blue',lw=3); ax.text(R['Emax_100keV']['C']-0.1,-0.42,'max at\n100 keV',color='tab:blue',ha='right',fontsize=18)
ax.set_yticks([0,1]); ax.set_yticklabels(['kick down','kick up\n(Si side)']); ax.set_ylim(-0.6,1.5); ax.set_xlim(11.5,20.5)
ax.set_xlabel('energy given to the C next to Si (eV)'); ax.set_title('MACE-MP-0: outcome of one electron hit')
for o in ['returns','Si-C bond inversion','C ejected']: ax.scatter([],[],s=300,color=cmap[o],edgecolor='k',label=o)
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.16),ncol=3,frameon=False,fontsize=19)
plt.tight_layout(); plt.savefig('share/figures/g22_v3_outcomes.png',dpi=90)

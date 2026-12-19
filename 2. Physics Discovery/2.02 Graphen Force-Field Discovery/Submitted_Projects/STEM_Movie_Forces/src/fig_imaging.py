import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
# values from imaging_sens.py (MACE 3-fold structure rendered and re-measured) and a3.py (data, 3-fold Si)
lab=['MACE\ntrue','image\nSi 6.5x,\nno tail','image\nSi 15x,\ntail 0.15','image\nSi 30x,\ntail 0.15','image\nSi 30x,\ntail 0.30','STEM\ndata']
v=[-3.2,-2.3,-2.8,-9.4,-13.9,0.9]; c=['tab:blue']+['0.6']*4+['k']
fig,ax=plt.subplots(figsize=(13,7.5)); b=ax.bar(range(6),v,color=c,width=0.65)
ax.errorbar([5],[0.9],yerr=[0.46],fmt='none',ecolor='tab:red',capsize=10,lw=3)
for i,x in enumerate(v): ax.text(i,x+(0.9 if x>0 else -0.9),f'{x:+.1f}%',ha='center',fontsize=18)
ax.axhline(0,color='0.4'); ax.set_xticks(range(6)); ax.set_xticklabels(lab,fontsize=16); ax.set_ylim(-16,3.5)
ax.set_ylabel('first-ring C-C change, seen from above (%)'); ax.set_title('Can the microscope explain the first-ring mismatch? No:\nimaging makes the ring look shorter, the data show it longer')
plt.tight_layout(); plt.savefig('../figures/g22_imaging_check.png',dpi=80)

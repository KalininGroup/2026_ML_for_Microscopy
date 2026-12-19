import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans'], 'font.size': 24})
dz_m = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8]
e_m = [0, 1.65, 5.34, 8.29, 9.42, 9.74, 10.53, 10.95, 11.07, 11.16, 11.21, 11.21]   # MACE, Colab output
dz_p = [0, 1, 2, 3, 4, 5]
e_p = [0, 6.036, 9.011, 10.580, 11.602, 11.860]                                     # PBE, spin-polarised, QE 7.6
fig, ax = plt.subplots(figsize=(10.8, 7.4))
ax.plot(dz_p, e_p, 'o-', color='k', lw=3.5, ms=13, label='DFT (PBE, our QE)')
ax.plot(dz_m, e_m, 's--', color='tab:blue', lw=3, ms=10, label='MACE-MP-0')
ax.axvline(6, color='0.55', ls=':', lw=2.5); ax.text(6.1, 2.0, 'MACE\ncutoff\n6 Å', color='0.35', fontsize=18)
ax.plot([5.12, 5.38], [11.86, 11.86], color='tab:red', lw=2); ax.plot([5.12, 5.38], [11.16, 11.16], color='tab:red', lw=2)
ax.annotate('', xy=(5.25, 11.12), xytext=(5.25, 11.9), arrowprops=dict(arrowstyle='<->', color='tab:red', lw=3, shrinkA=0, shrinkB=0))
ax.text(5.0, 12.75, 'DFT 0.7 eV higher', color='tab:red', fontsize=20, va='center', bbox=dict(facecolor='white', edgecolor='none', pad=1))
ax.set_xlabel('C next to Si pulled out, Si side (Å)'); ax.set_ylabel('energy relative to start (eV)')
ax.set_xlim(-0.3, 8.5); ax.set_ylim(-0.5, 13.5)
ax.legend(loc='lower right', frameon=False, fontsize=19)
plt.tight_layout(); plt.savefig('../figures/g22_pull.png', dpi=150)

import json; json.dump(dict(dz_PBE=dz_p,E_PBE_eV=e_p,dz_MACE=dz_m,E_MACE_eV=e_m,note='rigid pull of the C next to Si along +z (Si side), all other atoms fixed at MACE-relaxed positions; 5x5 graphene+Si, PBE spin-polarised, pslibrary 1.0.0, 40/320 Ry, k 3x3x1; 6 A PBE not converged'),open('../results/qe_pull_pbe.json','w'),indent=1)

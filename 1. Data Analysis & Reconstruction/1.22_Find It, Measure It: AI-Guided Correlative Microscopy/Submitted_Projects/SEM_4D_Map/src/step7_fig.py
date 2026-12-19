import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
d=json.load(open('physics_predictions.json'))['comparisons']
lab=['Brass\nCu-rich vs Zn-rich','Polymer\nLDPE vs PS','Wire\nNb3Sn vs Cu']
order=[0,2,1]
pred=[abs(d[i]['pred_bse_pct']) for i in order]; meas=[abs(d[i]['meas_bse_pct']) if d[i]['meas_bse_pct'] is not None else np.nan for i in order]
noise=[d[i]['noise_pct'] for i in order]
fig,ax=plt.subplots(figsize=(13,8)); x=np.arange(len(lab)); w=0.34
b1=ax.bar(x-w/2,pred,w,color='tab:blue',label='Predicted (Reuter + mass-fraction rule)')
b2=ax.bar(x+w/2,np.nan_to_num(meas),w,color='tab:orange',label='Measured (BSD sum, this dataset)')
for xi,n in zip(x,noise):
    if n: ax.plot([xi-0.45,xi+0.45],[n,n],'k--',lw=2.5)
ax.plot([],[],'k--',lw=2.5,label='Per-pixel noise (measured)')
for xi,v in zip(x,pred): ax.text(xi-w/2,v*1.15,(f'{v:.0f}%' if v>=10 else f'{v:.2g}%'),ha='center',fontsize=17)
for xi,v in zip(x,meas):
    if np.isfinite(v): ax.text(xi+w/2,v*1.15,f'{v:.2g}%',ha='center',fontsize=17)
    else: ax.text(xi+w/2,0.025,'no BSD\ndata',ha='center',fontsize=14,color='0.4')
ax.set_yscale('log'); ax.set_ylim(0.02,800); ax.set_xticks(x); ax.set_xticklabels(lab,fontsize=18)
ax.set_ylabel('BSE contrast between phases (%)',fontsize=21); ax.tick_params(labelsize=18)
ax.set_title('Can BSE see the two phases?',fontsize=22)
ax.legend(loc='upper left',fontsize=16,frameon=False)
plt.tight_layout(); plt.savefig('physics_bse_prediction.png',dpi=100)

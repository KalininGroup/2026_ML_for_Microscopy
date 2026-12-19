from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('batch27');s=json.loads((O/'summary.json').read_text());e=json.loads((O/'expanded_summary.json').read_text());f=pd.read_csv(O/'expanded_frame_results.csv');f=f[(f.status=='prior_unresolved')&(f.tests>=8)]
fig,ax=plt.subplots(1,3,figsize=(14.5,4.7),layout='constrained')
a=ax[0];v=[664,541,129,127];labs=['TIFF originales','Con intensidades útiles','Ambiguos pendientes','Sin pilotos'];bars=a.barh(np.arange(4),v,color=['#9aa9b5','#689ac0','#2c8597','#307e8a']);a.invert_yaxis();a.set(yticks=np.arange(4),yticklabels=labs,xlim=(0,740),title='Cobertura de datos');a.bar_label(bars,padding=4)
a=ax[1];x=np.arange(2);a.bar(x-.18,[1,7],.36,label='Evaluables',color='#689ac0');a.bar(x+.18,[0,0],.36,label='Preferencia robusta',color='#1c9976');a.set(xticks=x,xticklabels=['29 referencias\nestrictas','107 referencias\nexploratorias'],ylim=(0,8.5),ylabel='Patrones pendientes',title='Correlación entre TIFF');a.legend()
a=ax[2];x=np.arange(len(f));a.bar(x-.18,f.RMS_A,.36,label='A',color='#d89c4d');a.bar(x+.18,f.RMS_B,.36,label='B',color='#2b83b4');a.set(xticks=x,xticklabels=f.frame.astype(str),ylabel='RMS log-intensidad reservada',title='7 patrones: ninguna decisión unánime');a.legend()
fig.suptitle('Step 27 | Aspirina — Correlación empírica de spots originales',fontsize=15,fontweight='bold');fig.savefig(O/'Step27_Cross_Pattern.png',dpi=180);plt.close(fig)

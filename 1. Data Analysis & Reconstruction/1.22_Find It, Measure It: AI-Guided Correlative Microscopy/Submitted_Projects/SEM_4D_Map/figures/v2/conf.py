import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.family':'Liberation Sans','font.size':26,'axes.linewidth':1.5})
fig,a=plt.subplots(figsize=(9,5.6)); x=np.arange(2); w=0.36
c=[98.3,95.2]; f=[65.7,62.1]
a.bar(x-w/2,c,w*0.92,color='#2f5fa8',label='Marked confident'); a.bar(x+w/2,f,w*0.92,color='#b9bdc4',label='Marked unsure (grey)')
for xi,v in zip(x-w/2,c): a.text(xi,v+1.5,f'{v:.0f}%',ha='center',fontsize=24,color='#2f5fa8',fontweight='bold')
for xi,v in zip(x+w/2,f): a.text(xi,v+1.5,f'{v:.0f}%',ha='center',fontsize=24,color='#5b6068')
a.set_xticks(x); a.set_xticklabels(['Wire\n(91% confident)','Polymer\n(87% confident)'],fontsize=23); a.set_ylabel('Pixels right (%)'); a.set_ylim(0,140); a.set_yticks([0,25,50,75,100])
for k in ['right','top']: a.spines[k].set_visible(False)
a.legend(frameon=False,fontsize=21,loc='upper center',ncol=2)
plt.tight_layout(); plt.savefig('t_conf.png',dpi=130,facecolor='white',bbox_inches='tight'); plt.close(); Image.open('t_conf.png').convert('RGB').save('t_conf.png')
import json; d=json.load(open('sizes.json')); d['/home/claude/g122fig/t_conf.png']=Image.open('t_conf.png').size; json.dump(d,open('sizes.json','w'))

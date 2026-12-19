from twinlitho import *
import numpy as np,csv
from pathlib import Path
out=Path('robust')
a=np.load(out/'official.npz')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
fig,axs=plt.subplots(6,4,figsize=(10,13))
fig.subplots_adjust(left=.245,right=.97,top=.89,bottom=.07,wspace=.07,hspace=.15)
fig.text(.035,.956,'What survives development?',fontsize=22,weight='bold',color='#162b43')
fig.text(.035,.925,'TwinLitho  /  Simulated 40 nm fields  /  Dose scale 0–4  /  Exposure threshold 1',fontsize=12)
for ax,h in zip(axs[0],['Target','Dose','Developed','Error map']):ax.set_title(h,fontsize=12,weight='bold')
for row,(i,key,shifted) in enumerate([(12,'Original',0),(12,'Scaled',0),(12,'Refined',0),(12,'Physics',0),(4,'Original',1),(3,'Original',1)]):
    d=a[key][i];t=a['target'][i].astype(bool)
    e=TwinLitho(Process(dx=4,dy=0,gain=.87,core=1.35) if shifted else Process(dx=2,dy=-1)).forward(d)
    m=e>=1;score=metrics(m,t,.5)['IoU']
    for ax,v,cmap,cap in zip(axs[row],[t,d,m,t.astype(int)+2*m],['gray','viridis','gray',ListedColormap(['#101928','#ff8268','#50d5ed','#526077'])],[1,4,1,3]):
        ax.imshow(v,cmap=cmap,vmin=0,vmax=cap,interpolation='nearest');ax.axis('off')
    y=sum([axs[row,0].get_position().y0,axs[row,0].get_position().y1])/2
    label={'Original':'U-Net','Scaled':'Scaled U-Net','Refined':'Refined U-Net','Physics':'Physics'}[key]
    fig.text(.035,y+.033,label,weight='bold',fontsize=12)
    fig.text(.035,y-.042,a['ids'][i].replace('_',' ').title()+(' · shift' if shifted else '')+f'\nMean dose  {d.mean():.3f}\nPeak  {e.max():.3f}\nIoU  {score:.3f}',fontsize=10,linespacing=1.4)
for x,col,title in [(.25,'#d2472d','Missed target'),(.49,'#007a93','Excess exposure'),(.76,'#526077','Overlap')]:fig.text(x,.035,title,color=col,weight='bold')
fig.savefig(out/'maps.png',dpi=180)
fig.savefig(out/'preview.png',dpi=65)

"""Publication figures drawn only after sealing and evaluation."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from pathlib import Path
from PIL import Image
from replay import R,B,H,Dataset,ev
F=Path('figures')
ink='#102b41';teal='#007c74';orange='#c95024';blue='#406bb1';slate='#53697a'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#c7d4dc','xtick.color':slate,'ytick.color':slate,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def read(n):return pd.read_csv(R/(n+'.csv'))
def save(fig,n):
    fig.savefig(F/(n+'.png'),dpi=150,facecolor='white');plt.close(fig)
def preview(k):
    ds=Dataset('data/processed');y=ds.label(k);a=ds.image(k,B)
    p=np.load(R/f'{k}_{B}.npz');b,z=[ev.lift(p[t]) for t in ['base','coarse']]
    def overlay(x,t,u,c,d):
        pic=np.repeat((x*.78).astype('uint8')[:,:,None],3,2)
        pic[t]=c;pic[u]=d
        return pic
    return [a,y,b,z,overlay(a,z&~b,b&~z,[0,221,193],[255,170,50]),
            overlay(a,b&~y,~b&y,[255,95,50],[72,170,255])]
def regions():
    d=read('stress').query("view=='bse_low'")
    for r in d.itertuples():
        fig,axs=plt.subplots(2,3,figsize=(10.2,7.85))
        fig.subplots_adjust(left=.034,right=.966,top=.852,bottom=.086,wspace=.042,hspace=.137)
        fig.text(.035,.957,r.roi.replace('_',' '),fontsize=16,weight='bold')
        fig.text(.965,.957,'ACCEPT' if r.directional<=5 else 'ABSTAIN',ha='right',color=teal if r.directional<=5 else orange,fontsize=14,weight='bold')
        fig.text(.035,.915,f'Directional change {r.directional:.2f} pp    |    Net change {r.net:.2f} pp    |    Absolute error {r.error:.2f} pp    |    IoU {r.iou:.3f}',fontsize=11)
        titles=['BSE-L   /   first observation',f'Reference   {r.truth:.2f}%   /   evaluation only',f'Original mask   {r.value:.2f}%',f'Coarse stress mask   {r.value+r.gain-r.loss:.2f}%',f'Gains {r.gain:.2f}   /   losses {r.loss:.2f} pp',f'FP {r.fp_pp:.2f}   /   FN {r.fn_pp:.2f} pp']
        for ax,x,t in zip(axs.flat,preview(r.roi),titles):
            ax.imshow(x,cmap='gray',interpolation='antialiased');ax.set_title(t,loc='left',fontsize=10.3);ax.axis('off')
        fig.text(.035,.041,'Stress changes',weight='bold');fig.text(.166,.041,'+ gain',color=teal);fig.text(.23,.041,'− loss',color='#b47200')
        fig.text(.355,.041,'Mask errors',weight='bold');fig.text(.468,.041,'false positive',color=orange);fig.text(.582,.041,'false negative',color=blue)
        fig.text(.965,.041,'HCCI v1  /  CC BY 4.0',ha='right',color=slate)
        save(fig,r.roi)
def trade():
    fig,ax=plt.subplots(1,2,figsize=(12.4,4.55));fig.subplots_adjust(left=.073,right=.975,bottom=.2,top=.81,wspace=.29)
    fig.text(.03,.926,'When does a report earn its cost?',size=17,weight='bold')
    d=read('comparison').set_index('policy')
    for key,label,c,dx,dy in [('V4-0','LR all',ink,9,4),('v4.5','v4.5',orange,9,0),('Net','Net',blue,9,-2),('Directional','Primary',teal,-21,-15),('Licensed','3 retries',teal,-22,13),('Retry','5 retries',teal,-20,13),('HighAll','High all',ink,-40,10),('fitted_training_mean','Mean',slate,8,5),('fitted_always_low','Fitted low',slate,6,4),('otsu_always_low','Otsu low',slate,7,8),('fitted_random_upgrade','Random',slate,-22,-19),('fitted_quality_gate','Gate',slate,-15,9)]:
        r=d.loc[key];x=r.cost/5033164.8;y=r.accepted_mae
        ax[0].scatter(x,y,s=140*r.coverage,c=c,alpha=.78,edgecolors='white')
        ax[0].annotate(label,(x,y),xytext=(dx,dy),textcoords='offset points',fontsize=8.6,color=c)
    ax[0].set(xlim=(-1.5,28),ylim=(-2.5,25),xlabel='Cumulative observation cost  /  low-only cost',ylabel='Accepted MAE (pp)')
    ax[0].set_title('Marker area shows coverage',loc='left',fontsize=11)
    v=read('risk_coverage')
    for name,col,marker in [('old_rank',orange,'s'),('donor',slate,'^'),('directional',teal,'o')]:
        g=v[v.score==name];ax[1].plot(g.coverage*100,g.conditional_wrong*100,'-'+marker,color=col,label={'old_rank':'v4.5 rank + old values','donor':'Donor spread + LR','directional':'Directional + LR'}[name],linewidth=2.2 if name=='directional' else 1.5,markersize=5 if name=='directional' else 8)
    ax[1].set(xlim=(21,104),ylim=(-3,52),xticks=[25,50,75,100],xlabel='Coverage within each specimen (%)',ylabel='Wrong among accepted (%)')
    ax[1].legend(frameon=False,fontsize=8.4,loc='upper left');ax[1].set_title('Matched quotas of 1 to 4 reports per specimen',loc='left',fontsize=11)
    for a in ax:a.grid(axis='y',color='#e3eaee');a.set_axisbelow(True)
    fig.text(.075,.038,'Primary and Net nearly overlap. Random uses official seed 17. Donor and directional quota curves overlap.',fontsize=9,color=slate)
    save(fig,'error_cost_coverage')
def scatter(ax,d):
    for sc,marker in [('Detail','o'),('Overview','s')]:
        g=d[d.scale==sc];ax.scatter(g.directional,g.error,c=np.where(g.directional<=5,teal,orange),marker=marker,edgecolors='white',linewidth=.7,s=50,zorder=4,label=sc)
    ax.axvline(5,color=teal,linestyle='--',lw=1);ax.axhline(5,color=orange,linestyle=':',lw=1.2)
    ax.set(xscale='log',xticks=[1.5,3,5,10,20,40],xticklabels=['1.5','3','5','10','20','40'],xlim=(1.1,53),ylim=(-.7,21),xlabel='Larger directional change (pp, log scale)',ylabel='Area error (pp)')
    ax.minorticks_off()
    for _,r in d[d.error>5].iterrows():
        ax.annotate('WC' if 'WC' in r.roi else 'AC',(r.directional,r.error),xytext=(6 if 'WC' in r.roi else -17,0),textcoords='offset points',fontsize=8)
    ax.legend(frameon=False,fontsize=8,loc='upper left')
def main():
    F.mkdir(exist_ok=True);regions();trade()
    d=read('stress').query("view=='bse_low'")
    fig,ax=plt.subplots(figsize=(7,4.3));fig.subplots_adjust(top=.82,bottom=.16,left=.115,right=.975)
    fig.text(.045,.92,'Seven reports pass the two-direction test',size=15,weight='bold')
    fig.text(.045,.855,'Circles show Detail. Squares show Overview. Orange marks abstentions.',color=slate)
    scatter(ax,d);save(fig,'stress_test')
    print('12 region panels, stress test and coverage figure complete')
if __name__=='__main__':main()

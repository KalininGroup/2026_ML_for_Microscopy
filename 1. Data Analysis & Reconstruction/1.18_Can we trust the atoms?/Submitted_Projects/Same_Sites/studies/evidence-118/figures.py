"""Figures from the saved JSON, CSV and inputs. Matplotlib. Usage: python -E -B figures.py"""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import frames as FR
here=Path(__file__).resolve().parent
INK,SUB,GRID='#191919','#666666','#e4e4e4';BLUE,ORANGE,AQUA='#257de0','#f47230','#00b894';DBLUE,DORANGE='#338ced','#e76624'
import os
from matplotlib import font_manager as fm
# FAUSans Office if installed for the user or system. The font is licensed to FAU and is not stored in the repo.
FONT='DejaVu Sans'
for d in (os.path.join(os.environ.get('LOCALAPPDATA',''),'Microsoft','Windows','Fonts'),os.path.join(os.environ.get('WINDIR','C:/Windows'),'Fonts')):
    for f in sorted(Path(d).glob('FAUSansOffice-*.ttf')) if d and Path(d).is_dir() else []:
        fm.fontManager.addfont(str(f));FONT=fm.FontProperties(fname=str(f)).get_name()
plt.rcParams.update({'font.family':[FONT,'DejaVu Sans'],'font.size':9,'axes.edgecolor':'#bbbbbb','axes.labelcolor':INK,'xtick.color':SUB,'ytick.color':SUB,'text.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':9.5,'axes.titleweight':'bold','axes.titlelocation':'left'})
def failure():
    F=FR.load();J=json.loads((here/'frames.json').read_text());f=F[J['chosen_frame']-1];A=f['arm'];c=J['crop'];r0,c0,s=c['row0'],c['col0'],c['size']
    kept=A['raw']['ok']&A['gauss_archived']['ok']&A['gauss_first']['ok'];ret=A['raw']['ok']&~A['gauss_archived']['ok']&A['gauss_first']['ok'];lost=A['raw']['ok']&~A['gauss_archived']['ok']&~A['gauss_first']['ok']
    fig,ax=plt.subplots(1,4,figsize=(13.6,4.4),gridspec_kw=dict(width_ratios=[1,1,1,1.12]));panels=[('raw',f['x'],'Raw','no filter'),('gauss_archived',FR.processed(f['x'],'gauss_archived'),"Starter's smoothing pipeline",'scale, then filter'),('gauss_first',FR.processed(f['x'],'gauss_first'),'Filtered first','filter, then scale')]
    for a_,(arm,img,title,sub) in zip(ax,panels):
        a_.imshow(img,cmap='gray',interpolation='nearest');ok=A[arm]['ok']
        for j,(p,q) in enumerate(f['e']):
            P,Q=f['xy'][p],f['xy'][q]
            if ok[j]:
                col,lw,ls=('#ffffff',1.0,'-') if (kept[j] or arm=='raw' and not(ret[j] or lost[j])) else (DBLUE,2.4,'-')
                if arm=='raw' and ret[j]:col,lw=DBLUE,2.4
                if arm=='raw' and lost[j]:col,lw,ls=DORANGE,2.4,'-'
                a_.plot([P[0],Q[0]],[P[1],Q[1]],color=col,lw=lw,ls=ls,alpha=.95 if lw>1 else .55,solid_capstyle='round')
            elif A['raw']['ok'][j]:
                a_.plot([P[0],Q[0]],[P[1],Q[1]],color=DORANGE,lw=2.0,ls=(0,(2,2)))
        d=A[arm]['p'];a_.scatter(d[:,0],d[:,1],s=14,facecolors='none',edgecolors='#ffe27a',linewidths=.9)
        a_.set_xlim(c0-.5,c0+s-.5);a_.set_ylim(r0+s-.5,r0-.5);a_.set_xticks([]);a_.set_yticks([]);a_.set_title(title);a_.text(0,-.03,'%s · %d of %d measurable in frame'%(sub,int(ok.sum()),len(ok)),transform=a_.transAxes,fontsize=8,color=SUB,va='top')
        for sp in a_.spines.values():sp.set_visible(False)
    ax[0].legend(handles=[Line2D([],[],color=DBLUE,lw=2.4,label='lost by starter, back when filtered first'),Line2D([],[],color=DORANGE,lw=2.4,label='lost in both smoothed arms'),Line2D([],[],color=DORANGE,lw=2,ls=(0,(2,2)),label='not measurable in this panel'),Line2D([],[],color='#bbbbbb',lw=1,label='measurable in all three'),Line2D([],[],marker='o',ls='',mfc='none',mec='#c9a400',label='detection')],loc='upper center',bbox_to_anchor=(1.65,-.11),ncol=5,frameon=False,fontsize=8,handlelength=1.8,columnspacing=1.4)
    C=J['chosen'];hs,hf=np.array(C['height_starter']),np.array(C['height_first']);fr,fs,ff=(np.array(C[k]) for k in('found_raw','found_starter','found_first'));b=ax[3]
    g=[(fs&ff,'#9a9a9a','found in both orders','o'),(~fs&ff,BLUE,'found only when filtered first','D'),(~fs&~ff,ORANGE,'found in neither','s')]
    b.axvline(.25,color=INK,lw=.9,ls=(0,(4,3)));b.axhline(.25,color=INK,lw=.9,ls=(0,(4,3)));b.axvspan(0,.25,color=GRID,alpha=.55,lw=0)
    for m,col,lab,mk in g:b.scatter(hs[m],hf[m],s=30,color=col,marker=mk,edgecolors='white',linewidths=.8,label='%s (%d)'%(lab,int(m.sum())),zorder=3)
    b.set_xlim(0,.5);b.set_ylim(0,.6);b.set_xlabel("Peak height in the starter's processed image");b.set_ylabel('Peak height when filtered first');b.set_title('Same peaks, different cutoff');b.text(.255,.585,'cutoff 0.25',fontsize=8,color=SUB,va='top');b.text(.49,.03,'zoom near the cutoff;\n%d taller columns not shown'%int((hs>.5).sum()),fontsize=7.6,color=SUB,ha='right',va='bottom');b.grid(color=GRID,lw=.6);b.set_axisbelow(True)
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.2),frameon=False,fontsize=8,handletextpad=.3)
    fig.suptitle('Frame %d of 10 (%s), rows %d–%d, columns %d–%d'%(J['chosen_frame'],J['chosen_id'],r0,r0+s-1,c0,c0+s-1),x=.012,ha='left',fontsize=10,color=SUB)
    fig.subplots_adjust(left=.012,right=.99,top=.86,bottom=.27,wspace=.07);pos=b.get_position();b.set_position([pos.x0+.035,pos.y0,pos.width-.04,pos.height])
    fig.savefig(here/'fig1-failure.png',dpi=170,facecolor='white');plt.close(fig)
def tradeoff():
    R=list(csv.DictReader((here/'per_image.csv').open()));arms=[('raw',BLUE,'o'),('starter pipeline',ORANGE,'s'),('filtered first',AQUA,'D')]
    fig,ax=plt.subplots(1,4,figsize=(13.6,4.3),sharey=True);cols=[('coverage','Reference spacings measurable','share of the frame\'s reference spacings',lambda v:100*float(v),'%'),('agreement_px','Agreement with fitted references','px on shared spacings, lower is closer\n(starter and filtered first coincide)',float,''),('precision','Detection precision','starter metric',float,''),('extra','Extra detections','columns with no reference within 2 px',float,'')]
    for a_,(key,title,sub,fn,unit) in zip(ax,cols):
        for fr in range(1,11):
            v=[fn(r[key]) for r in R if int(r['frame'])==fr];a_.plot([min(v),max(v)],[fr,fr],color='#cfcfcf',lw=1.2,zorder=1)
        for k,(arm,col,mk) in enumerate(arms):
            v=[fn(r[key]) for r in R if r['arm']==arm];y=np.arange(1,11)+(k-1)*.18
            a_.scatter(v,y,s=34,color=col,marker=mk,edgecolors='white',linewidths=.8,zorder=3,label=arm)
        a_.set_title(title);a_.set_xlabel(sub,fontsize=8,color=SUB);a_.grid(axis='x',color=GRID,lw=.6);a_.set_axisbelow(True);a_.set_yticks(range(1,11));a_.tick_params(length=0)
        if unit:a_.xaxis.set_major_formatter(lambda x,_:'%d%%'%x)
    ax[0].set_ylabel('Experimental frame');ax[0].invert_yaxis()
    ax[0].legend(loc='upper center',bbox_to_anchor=(2.15,-.2),ncol=3,frameon=False,fontsize=8.5)
    fig.subplots_adjust(left=.045,right=.99,top=.92,bottom=.24,wspace=.1);fig.savefig(here/'fig2-tradeoff.png',dpi=170,facecolor='white');plt.close(fig)
def simulation():
    S=json.loads((here/'simulation.json').read_text());fig,ax=plt.subplots(1,3,figsize=(11.6,4.3),sharey=True,sharex=True)
    for a_,i in zip(ax,S['panel_index']):
        a_.plot([0,22],[0,22],color=INK,lw=.9,ls=(0,(4,3)),zorder=1);a_.text(13.2,15.1,'ideal agreement',fontsize=8,color=SUB,ha='center',va='center',rotation=45)
        for key,col,mk,lab in(('joint','#257de0','o','Ti and O together'),('Ti',ORANGE,'s','Ti only, O fixed')):
            d=S['thermal'][key];x=np.array(S['imposed_pm']);m=np.array([d[str(v)]['recovered_pm'][i] for v in S['imposed_pm']]);lo=np.array([d[str(v)]['lo_pm'][i] for v in S['imposed_pm']]);hi=np.array([d[str(v)]['hi_pm'][i] for v in S['imposed_pm']])
            a_.plot(x,m,color=col,lw=2,zorder=2);a_.errorbar(x,m,yerr=[m-lo,hi-m],fmt='none',ecolor=col,elinewidth=1.4,capsize=3,zorder=2);a_.scatter(x,m,s=46,color=col,marker=mk,edgecolors='white',linewidths=1,zorder=3,label=lab)
        if i==0:
            st=S['static_3p1nm']['Ti'];a_.scatter(S['imposed_pm'],[st[str(v)] for v in S['imposed_pm']],s=40,facecolors='none',edgecolors=ORANGE,marker='s',linewidths=1.4,zorder=3,label='Ti only, static slab (archived)')
        a_.set_title('%.1f nm'%S['nm'][i]);a_.grid(color=GRID,lw=.6);a_.set_axisbelow(True);a_.set_xlim(0,22);a_.set_ylim(0,22);a_.set_xticks([0,5,10,20]);a_.set_yticks([0,5,10,15,20]);a_.set_aspect('equal');a_.set_xlabel('Imposed displacement (pm)')
    ax[0].set_ylabel('Recovered displacement (pm)');ax[0].legend(loc='upper left',frameon=False,fontsize=8,handletextpad=.3)
    fig.text(.045,.035,'Simulated SrTiO₃ along [001], unfiltered and noiseless. 200 keV, 22 mrad, HAADF 60–110 mrad, no aberrations or source size, frozen phonons, 4 configurations × 4 blocks. Bars: 95% interval across blocks.',fontsize=7.6,color=SUB)
    fig.subplots_adjust(left=.045,right=.99,top=.92,bottom=.17,wspace=.06);fig.savefig(here/'fig3-simulation.png',dpi=170,facecolor='white');plt.close(fig)
if __name__=='__main__':
    failure();tradeoff()
    if (here/'simulation.json').exists():simulation()
    print('figures written, font:',FONT)

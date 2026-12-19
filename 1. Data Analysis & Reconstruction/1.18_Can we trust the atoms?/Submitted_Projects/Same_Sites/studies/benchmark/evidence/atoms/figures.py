"""Notebook figures, rendered from the archived tables and selected public inputs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path
import pandas as pd
INK='#142F3A';TEAL='#006C64';BRICK='#A33D1A';SLATE='#506676';PALE='#DBE5E5';GOLD='#FFB94A';MINT='#5CF7CE'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':SLATE,'axes.edgecolor':PALE,'text.color':INK,
    'xtick.color':SLATE,'ytick.color':SLATE,'figure.facecolor':'white','savefig.facecolor':'white',
    'svg.fonttype':'none','savefig.dpi':145})
METHODS={'starter':('Starter',SLATE,'s'),'agreement':('Agreement',TEAL,'o'),
         'count_gap':('Count gap',BRICK,'D'),'nonzero':('Nonzero pixels','#71529B','^')}

def examples(source,domain):
    # Each input is an exact saved case, with unmodified image data and match indices.
    source=Path(source)
    fig,axes=plt.subplots(2,3,figsize=(11.4,8.65))
    fig.subplots_adjust(left=.055,right=.954,top=.828,bottom=.128,wspace=.07,hspace=.235)
    fig.text(.045,.956,'Which distances can we still measure?',size=20,weight='bold',va='top')
    fig.text(.046,.896,domain+'    /    A passing frame with lost distances, then the lowest smoothed detection F1.',color=SLATE,size=10.4)
    for i in range(2):
        with np.load(source/f'case-{i}.npz',allow_pickle=False) as x:
            row=axes[i]
            im,sm,xy,a,b,rb,edges,paired=[x[k] for k in ['im','sm','xy','a','b','rb','edges','paired']]
            missing=rb<0
            limit=max(float(np.percentile(im,.1)),float(im.min()))
            hi=float(np.percentile(im,99.95))
            # The processed image is in percentile-scaled units. Convert back for a common display window.
            for j,image in enumerate([im,sm,sm]):
                row[j].imshow(image,cmap='gray',vmin=limit,vmax=max(limit+1e-8,hi),interpolation='nearest')
                row[j].set_xlim(-.5,im.shape[1]-.5);row[j].set_ylim(im.shape[0]-.5,-.5)
            if i==0:
                for ax,msg in zip(row,['Raw image','Smoothed + detections','Distance audit']):
                    ax.set_title(msg,fontsize=11.2,weight='bold',pad=8)
            row[1].scatter(*b.T,s=30,facecolors='none',edgecolors=MINT,lw=1.)
            row[1].scatter(*b[~paired].T,marker='s',s=54,facecolors='none',edgecolors=GOLD,lw=1.)
            available=(rb[edges]>=0).all(axis=1)
            from matplotlib.collections import LineCollection
            if len(edges):
                row[2].add_collection(LineCollection(xy[edges[available]],colors='#77D5C9',alpha=.7,linewidths=.9))
                row[2].add_collection(LineCollection(xy[edges[~available]],colors=GOLD,linewidths=1.5))
            row[2].scatter(*xy[~missing].T,c='white',s=5,linewidths=0)
            row[2].scatter(*xy[missing].T,c=GOLD,s=34,lw=1.55,marker='x')
            caption=[f"{str(x['label'])}   ·   Raw F1 {float(x['raw_f1']):.3f}",f"Smoothed F1 {float(x['f1']):.3f}   ·   Agreement {float(x['score']):.3f}",
                     f"{int(available.sum())} / {len(edges)} distances available"]
            for ax,label in zip(row,caption):
                ax.set_axis_off()
                ax.text(.5,-.058,label,ha='center',va='top',size=9.6,weight='bold',transform=ax.transAxes)
    fig.add_artist(plt.Rectangle((.058,.030),.884,.054,transform=fig.transFigure,facecolor=INK,edgecolor='none'))
    markers=[Line2D([],[],marker=t,ls='none',mec=c,ms=7,mfc='none',mew=1.3) for t,c in [('o',MINT),('s',GOLD),('x',GOLD)]]
    markers+=[Line2D([],[],color=MINT,lw=1.5),Line2D([],[],color=GOLD,lw=1.5)]
    fig.legend(markers,['Detection','No raw match','Missed reference','Available link','Unavailable link'],loc='center',
        bbox_to_anchor=(.50,.057),frameon=False,ncol=5,labelcolor='white',fontsize=9.3,columnspacing=1.5,handletextpad=.4)
    fig.text(.058,.008,'ParticleLocSeg · Eliasson (2024), CC BY 4.0 · Display contrast shared within each row. Audit colors use references.',size=8.5,color=SLATE)
    return fig

def ranking(folder):
    curves=pd.read_csv(Path(folder)/'coverage.csv')
    z=curves[curves.stratum=='all']
    fig,axs=plt.subplots(1,2,figsize=(11.2,5.25),gridspec_kw={'width_ratios':[1.06,1]})
    fig.subplots_adjust(left=.079,right=.965,top=.717,bottom=.255,wspace=.29)
    fig.text(.035,.955,'The same detections, different review queues',size=19,weight='bold',va='top')
    fig.text(.036,.837,'Synthetic test  /  Whole images are ranked from most to least confident. Fewer failures is better.',size=10.7,color=SLATE)
    for key,(title,col,marker) in METHODS.items():
        one=z[z['rank']==key].sort_values('coverage')
        # A slight x offset makes identical failure counts visible.
        j=list(METHODS).index(key)
        axs[0].plot(one.coverage*100+(j-1.5)*.8,one.accepted_fail,label=title,color=col,
            marker=marker,ms=5.8,markerfacecolor='white',markeredgewidth=1.5,lw=1.6)
        levels=curves[(curves.stratum!='all')&(curves['rank']==key)&(curves.requested_coverage==.75)].sort_values('stratum')
        axs[1].plot(np.arange(len(levels))+(j-1.5)*.08,levels.accepted_fail,color=col,marker=marker,
                    ms=5.6,markerfacecolor='white',markeredgewidth=1.5,lw=1.5)
    for a,title,xt,xlab in zip(axs,['One mixed batch','75% kept within each level'],[[25,50,75,100],range(12)],['Accepted images (%)','Variant index']):
        a.set_axisbelow(True);a.grid(axis='y',color=PALE,linewidth=.7)
        a.set_title(title,loc='left',size=12,pad=11,weight='bold')
        a.set_xlabel(xlab,labelpad=7);a.set_ylabel('Accepted failures')
        a.set_xticks(xt);a.set_ylim(bottom=-.8);a.tick_params(length=0,pad=5)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.052),ncol=4,frameon=False,fontsize=10)
    fig.text(.036,.021,'Slight horizontal offsets separate overlapping points. Variant indices are used for reporting only.',size=9,color=SLATE)
    return fig

def edge_figure(results):
    root=Path(results)
    df=pd.read_csv(root/'exploration/peaks.csv')
    sm=df[df.method=='gaussian']
    per=pd.read_csv(root/'exploration/per_frame.csv')
    fig,ax=plt.subplots(1,2,figsize=(11.6,5.25),gridspec_kw={'width_ratios':[1,1.15]})
    fig.subplots_adjust(left=.077,right=.965,top=.72,bottom=.228,wspace=.27)
    fig.text(.037,.957,'The centers improved. Some distances disappeared.',size=18.6,weight='bold',va='top')
    fig.text(.038,.846,'Experimental transfer  /  Ten annotated frames, each 128 × 128 pixels. Reference labels are approximate.',color=SLATE,size=10.4)
    for i,r in per.iterrows():
        a,b=r.raw_pairs/r.pairs*100,r.smooth_pairs/r.pairs*100
        ax[0].plot([a,b],[i,i],color='#9dafb5',lw=1.6,zorder=1)
        ax[0].scatter(a,i,c=SLATE,s=30,marker='o',label='Raw' if i==0 else None)
        ax[0].scatter(b,i,c=TEAL,s=30,marker='D',label='Smoothed' if i==0 else None)
    ax[0].set_xlim(73,101)
    ax[0].set_xticks([75,80,85,90,95,100])
    ax[0].legend(loc='upper center',bbox_to_anchor=(.5,-.195),ncol=2,frameon=False,fontsize=9)
    ax[0].set_xlabel('Available reference distances (%)',labelpad=7)
    ax[0].set_title('Eight frames lost coverage',loc='left',size=12,pad=12,weight='bold')
    ax[1].axvspan(0,2,color='#f5dfd1',alpha=.95)
    ax[1].axvline(2,color=BRICK,lw=.9,ls='--')
    for key,c,size in [(1,SLATE,8),(0,BRICK,13)]:
        group=sm[sm.matched==key]
        # Stable offsets separate overlapping peaks, without shifting their x coordinates.
        frame=np.array([int(t.split('-')[-2]) for t in group.frame])
        y=frame+.33*np.sin(group['index'].to_numpy()*2.399963)
        ax[1].scatter(group.distance_to_outer_pixel_center_px,y,color=c,s=size,alpha=.68 if key else .94,
                      lw=0,label='Matched (651)' if key else 'Unmatched (51)')
    ax[1].set_xscale('symlog',linthresh=2,base=2)
    ax[1].set_xlim(-.12,66);ax[1].set_xticks([0,1,2,4,8,16,32,64],[0,1,2,4,8,16,32,64])
    ax[1].set_xlabel('Distance to outermost pixel center (px)',labelpad=7)
    ax[1].set_title('All 51 unmatched peaks were near an edge',loc='left',size=11.6,pad=12,weight='bold')
    ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.195),ncol=2,frameon=False,fontsize=9,markerscale=1.4)
    for a in ax:
        a.set_yticks(range(10),[f'{i:02d}' for i in range(10)])
        a.set_ylim(9.6,-.6)
        a.tick_params(length=0,pad=4)
        a.set_axisbelow(True);a.grid(axis='y',color=PALE,linewidth=.7)
    ax[0].set_ylabel('Frame')
    fig.text(.037,.022,'Edge analysis is exploratory. The right axis is linear to 2 px and doubles thereafter. Each dot is a smoothed detection.',color=SLATE,size=8.9)
    return fig

def border_case(results):
    src=Path(results)
    with np.load(src/'experimental/cases/case-1.npz',allow_pickle=False) as d:
        im,xy,raw,sm,denoised=[d[k] for k in ('im','xy','a','b','sm')]
        label=str(d['label'])
    detections=pd.read_csv(src/'exploration/peaks.csv')
    frame=detections[detections.frame.str.endswith(label[-2:]+'-original')]
    fig,ax=plt.subplots(1,3,figsize=(11.5,5.23))
    fig.subplots_adjust(left=.035,right=.965,top=.765,bottom=.172,wspace=.07)
    fig.text(.04,.955,'The strongest agreement had the lowest F1',size=19,weight='bold',va='top')
    fig.text(.04,.839,'Experimental '+label.lower()+'  /  Both passes reported the same 13 extra peaks. The annotations cannot tell us why.',color=SLATE,size=10.5)
    low,high=np.percentile(im,[.1,99.95])
    for i,(tag,img,pts) in enumerate([('reference',im,xy),('raw',im,raw),('gaussian',denoised,sm)]):
        a=ax[i]
        a.imshow(img,cmap='gray',vmin=low,vmax=high,interpolation='nearest')
        a.set_xlim(-4,131);a.set_ylim(131,-4);a.set_facecolor(INK)
        a.set_xticks([]);a.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(False)
        a.set_title(['Annotated positions','Raw detections','Smoothed detections'][i],loc='left',fontsize=11.5,weight='bold',pad=8)
        if i:
            mask=frame[frame.method==tag].sort_values('index').matched.to_numpy().astype(bool)
            a.scatter(*pts[mask].T,s=24,facecolors='none',edgecolors=MINT,lw=1)
            a.scatter(*pts[~mask].T,s=49,marker='s',facecolors='none',edgecolors=GOLD,lw=1.65)
            label2=f'{mask.sum()} matched    {len(pts)-mask.sum()} unmatched'
        else:
            a.scatter(*pts.T,s=23,facecolors='none',edgecolors='white',lw=1.05)
            label2=f'{len(pts)} supplied references'
        a.text(.5,-.077,label2,ha='center',va='top',size=10,weight='bold',transform=a.transAxes)
    fig.text(.04,.051,'Gold squares mark unmatched detections. Green circles show matches within 2 px. Image contrast is shared.',color=SLATE,size=9.4)
    fig.text(.04,.016,'ParticleLocSeg · Eliasson (2024), CC BY 4.0 · Selected by lowest Gaussian F1 before the boundary audit.',color=SLATE,size=8.7)
    return fig

"""Export quantitative data separately from the display-normalized overview."""
import numpy as np
from scipy.ndimage import map_coordinates,shift,gaussian_filter
from models import P
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
from measure import grid,disk,ring
import csv,json
from pathlib import Path
from PIL import Image
from io import BytesIO
import base64

blue='#11749B';orange='#BF4B24';ink='#152F40'
colors=[blue,orange]
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#A5B5BD','xtick.major.size':0,'ytick.major.size':0,'font.size':10})
def maps():
    src=np.load('field.npy',mmap_mode='r')
    motion=np.load('motion.npz')
    pos=motion['fusion']
    usable=motion['usable']
    v=np.round(np.arange(20,-21,-1)/10,1)
    # Only link-supported patches and fields are distributed as quantitative products.
    patches=np.full((41,2,2,41,41),np.nan,dtype='float32')
    aligned=np.full((41,256,256),np.nan,dtype='float32')
    drift=(pos-P).mean(axis=1)
    for j in range(41):
        maps=[]
        for i in range(2):
            m=src[2*j+i,6]
            for k in range(2):
                if usable[j,k]:
                    patches[j,k,i]=map_coordinates(m,pos[2*j+i,k,:,None,None]+grid,order=1)
            maps.append(shift(m,-drift[2*j+i],order=1,mode='constant',cval=np.nan))
        if usable[j].all(): aligned[j]=np.mean(maps,axis=0)
    np.savez_compressed('maps.npz',V=v,usable=usable,reference_yx=P,
        mean_trace_nA=aligned,patch_nA=patches,scan=np.arange(24,106).reshape(41,2),
        common_shift_yx=drift.reshape(41,2,2),track_yx=pos.reshape(41,2,2,2),nm_per_pixel=86/255)
    rows=list(csv.DictReader(open('iv.csv')))
    diffs=[]
    for j,k in np.ndindex(41,2):
        r=rows[2*j+k]
        assert int(r['usable'])==usable[j,k] and float(r['V'])==v[j]
        if not usable[j,k]:assert np.isnan(patches[j,k]).all();continue
        for i in range(2):
            p=patches[j,k,i]
            diff=p[disk].mean()-p[ring].mean()
            diffs.append(abs(diff-float(r['contrast_'+'ab'[i]])))
    assert np.max(diffs)<2e-6
    print('verified',len(diffs),'independent patch contrasts, max residual',np.max(diffs))
    fig,ax=plt.subplots(2,3,figsize=(11,8.65))
    fig.subplots_adjust(left=.045,right=.955,bottom=.092,top=.855,hspace=.32,wspace=.115)
    fig.text(.045,.954,'Two candidate sites across the bias sweep',size=19,weight='bold')
    fig.text(.045,.919,'First repeat in native pixels   /   Rings mark supported locations   /   Gray crosses mark rejected estimates',size=10.5)
    for a,j in zip(ax.ravel(),[1,9,17,20,24,32]):
        z=gaussian_filter(src[j*2,6],1.6)
        lo,hi=np.percentile(z,[.25,99.75])
        a.imshow(z,cmap='gray',vmin=lo,vmax=hi)
        for k,(y,x) in enumerate(pos[2*j]):
            if usable[j,k]:
                color=['#61DCFF','#FFAA71'][k]
                a.add_patch(Circle((x,y),13,ec=color,fill=False,lw=1.6))
                a.text(x+18,y+4,str(k),color=color,fontsize=10,weight='bold',bbox=dict(facecolor='#1E2A33',edgecolor='none',pad=1.8))
            else:
                a.plot(x,y,'x',color='#DAE4E9',ms=10,mew=1.7)
        a.set_title(f'{v[j]:+.1f} V    /    scan {24+j*2}',fontsize=11,loc='left')
        a.text(.02,.03,f'{lo:.3g} to {hi:.3g} nA',color='white',transform=a.transAxes,fontsize=9,
               bbox=dict(facecolor='#16232D',edgecolor='none',pad=2))
        a.plot([208,208+10*255/86],[238,238],color='white',lw=3)
        a.axis('off')
    fig.text(.045,.033,'White bar 10 nm. Each frame has its own grayscale limits. Gaussian smoothing (1.6 px) is for display only.',size=10)
    fig.savefig('maps.png',dpi=155)
    plt.close(fig)
    # Small grayscale PNGs for a standalone field viewer, with per-pair display range.
    frames=[]
    for j in range(41):
        pair=np.array([gaussian_filter(m,1.6) for m in src[2*j:2*j+2,6]])
        lo,hi=np.percentile(pair,[.25,99.75])
        frames.append(dict(lo=lo,hi=hi,images=[]))
        for frame in pair:
            buff=BytesIO()
            Image.fromarray(np.clip(255*(frame-lo)/(hi-lo),0,255).astype('uint8')).save(buff,format='PNG')
            frames[-1]['images'].append(base64.b64encode(buff.getvalue()).decode())
    Path('frames.json').write_text(json.dumps(frames))
    return v,rows
def curves(v,rows):
    fig,axes=plt.subplots(2,2,figsize=(11,7.3),gridspec_kw={'width_ratios':[1,1.4]})
    fig.subplots_adjust(left=.09,right=.965,wspace=.25,hspace=.38,bottom=.15,top=.80)
    fig.text(.06,.935,'Current at the two tracked sites',weight='bold',size=19)
    fig.text(.06,.887,'Track 0',color=blue,weight='bold',size=12)
    fig.text(.155,.887,'Track 1',color=orange,weight='bold',size=12)
    fig.text(.25,.887,'Points show the repeat mean. Bars span both measurements. Shading marks rejected settings.',size=10)
    for i,tag in enumerate(['current','contrast']):
        for col,(lo,hi,scale,unit) in enumerate([(-.6,.5,1000,'pA'),(.5,2.,1,'nA')]):
            a=axes[i,col]
            for k in range(2):
                records=rows[k::2]
                ok=np.array([int(r['usable']) for r in records],bool)
                visible=(v>=lo)&(v<=hi)
                values=np.array([float(r[tag+'_mean']) for r in records])*scale
                errors=np.array([float(r[tag+'_half_range']) for r in records])*scale
                if k==0:
                    for x in v[visible&~ok]:
                        a.axvspan(x-.05,x+.05,fc='#E1E7EB',ec='none',zorder=0)
                values[~ok|~visible]=np.nan
                a.errorbar(v,values,yerr=np.where(ok&visible,errors,np.nan),color=colors[k],lw=1.6,marker='o',ms=4,capsize=2,elinewidth=1)
            a.set_xlim(lo-.05,hi+.05)
            a.set_xticks(np.arange(lo,hi+.01,.2))
            a.set_title(('Disk current' if i==0 else 'Disk minus annulus')+'  ('+unit+')',loc='left',size=11,weight='bold')
            a.grid(axis='y',color='#DDE4E7',lw=.8)
            a.axhline(0,color='#88959E',lw=.8)
            if i==1:a.set_xlabel('Surface bias (V)')
    fig.text(.06,.04,'22 of 41 settings retained per track. The rejected interval from −2.0 to −0.6 V is largely outside the plotted range.',size=10)
    fig.savefig('iv.png',dpi=155)
    plt.close(fig)
if __name__=='__main__':curves(*maps())

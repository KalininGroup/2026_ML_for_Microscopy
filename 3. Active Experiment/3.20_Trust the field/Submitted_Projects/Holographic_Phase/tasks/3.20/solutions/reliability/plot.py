"""Diagnostic graphics, reading saved arrays without re-running inference."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize


def read(path):
    return json.loads(path.read_text())


def gallery(folder, destination):
    examples = read(folder/'examples.json')
    rows = {r['seed']:r for r in read(folder/'online.json')['rows']}
    fig, axes = plt.subplots(3, 5, figsize=(13.5, 8.4), width_ratios=[1,1,1,1,1.12])
    fig.subplots_adjust(left=.04,right=.96,top=.81,bottom=.12,wspace=.15,hspace=.22)
    fig.text(.04,.94,'When confidence misses a phase error', weight='bold',size=21,color='#102f44')
    fig.text(.04,.895,'Synthetic replay   /   fixed radius 8   /   magenta marks pointwise uncertainty above 0.03 rad',size=12)
    titles = ['Truth · rad','Phase + uncertainty','Gradient · rad/px','1.96 × SE · rad','Scalar decision']
    for ax,title in zip(axes[0],titles):
        ax.set_title(title, fontsize=11,weight='bold',pad=10)
    for i,mode in enumerate(('clean','persistent','invisible')):
        eg = examples[mode]
        row = rows[eg['seed']]
        with np.load(folder/(mode+'.npz'), allow_pickle=False) as z:
            p, truth, h = z['phase'], z['truth'], z['se']*1.96
            g = np.linalg.norm(z['gradient'],axis=0)
        for j,(a,cmap,lo,hi) in enumerate(((truth,'RdBu_r',-.55,.55),(p,'RdBu_r',-.55,.55),
                                        (g,'viridis',0,.045),(h,'magma',0,.075))):
            ax = axes[i,j]
            im = ax.imshow(a,cmap=cmap,norm=Normalize(lo,hi),interpolation='nearest')
            ax.set(xticks=[],yticks=[])
            if j==1:
                mask = np.empty((*h.shape,4))
                mask[:]=[.98,.02,.69,0]
                mask[...,3]=.55*(h>.03)
                ax.imshow(mask)
                for x in (16,80):
                    ax.add_patch(Rectangle((x-.5,41.5),32,43,ec='white',fc='none',lw=1))
            if i==2:
                cb = fig.colorbar(im,cax=ax.inset_axes([0,-.12,1,.05]),orientation='horizontal')
                cb.ax.tick_params(labelsize=8)
        ax = axes[i,4]
        ax.axis('off')
        ax.text(0,.82,mode.upper(),weight='bold',size=11,color='#42536a')
        col = '#b23827' if row['wrong'] else '#097168' if row['decision']=='accept' else '#996417'
        ax.text(0,.59,row['decision'].upper()+(' · WRONG' if row['wrong'] else ''),weight='bold',size=13,color=col)
        ax.text(0,.04, f"{row['object_frames']} + {row['reference_frames']} frames\nError  {row['measurement_error_rad']:.3f} rad\nHalf-width  {row['half_width_rad']:.3f} rad", linespacing=1.6,size=10)
    fig.text(.04,.018,'SE = repeat standard error. White boxes mark the two measurement regions. The overlay excludes systematic bias.',fontsize=10,color='#42536a')
    fig.savefig(destination,dpi=130)
    plt.close(fig)


def performance(folders,destination):
    fig, axes = plt.subplots(1,len(folders),figsize=(11,4.4),squeeze=False)
    fig.subplots_adjust(left=.12,right=.96,bottom=.21,top=.76,wspace=.48)
    fig.text(.04,.89,'Wrong decisions at equal acquisition cost',fontsize=18,weight='bold',color='#102f44')
    for ax,folder in zip(axes[0], folders):
        names = ('time','noise','reference')
        vals = [read(folder/(a+'.json'))['summary'] for a in names]
        assert all(r['accepted']==48 and r['mean_frames']==32 for r in vals)
        bad = [r['wrong'] for r in vals]
        ax.barh([2,1,0],[48]*3,color='#e6eeef',height=.58)
        bars=ax.barh([2,1,0],bad,color=['#526875','#526875','#b64b2b'],height=.58)
        ax.bar_label(bars,padding=6,fontsize=11)
        ax.set(xlim=(0,48),xticks=[0,12,24,36,48],yticks=[2,1,0],yticklabels=['Time','Noise','Reference'])
        ax.set_title('Panel '+folder.name,loc='left',size=11,weight='bold')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.04,.045,'Each bar covers 48 accepted scenes out of 96. Each scene costs 16 object and 16 reference frames.',fontsize=10)
    fig.savefig(destination,dpi=130)
    plt.close(fig)


if __name__=='__main__':
    import sys
    root = Path(sys.argv[1])
    folders=[root/k for k in ('920130','930150')]
    gallery(folders[0],root/'diagnostic.png')
    performance(folders,root/'comparison.png')

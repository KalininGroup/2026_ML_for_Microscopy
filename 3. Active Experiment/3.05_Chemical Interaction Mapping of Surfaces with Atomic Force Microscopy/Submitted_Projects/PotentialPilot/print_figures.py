"""Figures at final print size. No cropping or filtering of experimental maps."""
import csv
from pathlib import Path
import h5py
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import findfont
from benchmark import OUT, reference, local
from plant import DATA

WIDTH = 184/25.4
ink,teal,orange,blue = '#231F20','#007B78','#84004C','#0066A5'
olive='#647332'
findfont('Arial',fallback_to_default=False)
mpl.rcParams.update({'font.family':'Arial','font.size':10,'axes.titlesize':10,'axes.titleweight':'normal',
                      'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic',
                      'xtick.color':'black','ytick.color':'black','axes.edgecolor':'black','axes.linewidth':0.75,'xtick.major.width':0.75,'ytick.major.width':0.75,
                      'axes.spines.top':False,'axes.spines.right':False,'text.color':'black','axes.labelcolor':'black'})


def maps(path, raw):
    fig=plt.figure(figsize=(WIDTH,2.24))
    if raw:
        with h5py.File(DATA) as h:
            fields=[1000*h['Current'][:,:,0]]+[h['FrequencyShift'][:,:,i] for i in (0,100,400)]
        names=[r'$I$ (pA)   0 Å',r'$\mathrm{\Delta}f$ (Hz)   0 Å',r'$\mathrm{\Delta}f$ (Hz)   1 Å',r'$\mathrm{\Delta}f$ (Hz)   4 Å']
    else:
        fields=[local(*reference())[...,0]]
        for method in ['fast_raw','pilot']:
            with np.load(OUT/f'clean_2026_60_{method}.npz') as data:
                fields.append(local(data['u'],data['f'])[...,0])
        fields.append(abs(fields[2]-fields[0]))
        names=['Full reference','Fast raster','PotentialPilot','Absolute error']
    for i,(field,name) in enumerate(zip(fields,names)):
        left=.016+.248*i
        ax=fig.add_axes([left,.19,.225,.726])
        ax.set_title(name,pad=3,fontweight='bold' if name=='PotentialPilot' else 'normal')
        ax.set_axis_off()
        lo,hi=(field.min(),field.max()) if raw or i==3 else (-80,4)
        image=ax.imshow(field,interpolation='nearest',vmin=lo,vmax=hi,
                        cmap='viridis' if raw and i else ('inferno' if i==3 and not raw else 'magma'))
        if i==0:
            length=50 if raw else 12.5
            ax.plot([2,2+length],[len(field)*.93]*2,color='white',linewidth=2)
        bar=fig.colorbar(image,cax=fig.add_axes([left+.026,.127,.173,.038]),
                         orientation='horizontal',ticks=[lo,hi])
        bar.ax.set_xticklabels([f'{v:.2f}' if raw or i==3 else f'{v:g}' for v in (lo,hi)])
        bar.ax.tick_params(length=2,pad=1)
        bar.outline.set_visible(False)
    fig.savefig(path,dpi=320)
    plt.close(fig)


def chart(path,stress):
    rows=list(csv.DictReader(open('results/summary.csv')))
    fig,axes=plt.subplots(1,2,figsize=(WIDTH,2.43))
    fig.subplots_adjust(left=.083,right=.981,bottom=.215,top=.77,wspace=.34)
    controls=[('raster','Slow raster',olive,'s'),('fast_raw','Fast raster',orange,'^'),
              ('fast_grid','Phase grid',blue,'D'),('pilot','PotentialPilot',teal,'o')]
    for ax in axes:
        ax.grid(axis='y',color='#969696',linestyle=':',linewidth=.55,alpha=.65)
        ax.set_axisbelow(True)
    if stress:
        controls.pop(1)
        for i,(m,label,c,_) in enumerate(controls):
            data=[r for r in rows if r['case']!='clean' and r['method']==m]
            axes[0].bar(np.arange(3)+.26*(i-1),[float(r['local']) for r in data],.25,
                        yerr=[float(r['local_sd']) for r in data],capsize=2,color=c,label=label,edgecolor='black',linewidth=.5,hatch=['','///','..'][i],alpha=1.0 if m=='pilot' else .5,error_kw={'alpha':.86,'elinewidth':.85})
        axes[0].set(xticks=range(3),xticklabels=['Noise','+ Drift','Severe'],ylabel=r'$W$ RMSE (meV)')
        coverage=list(csv.DictReader(open('results/coverage.csv')))
        axes[1].plot([.45,1],[.45,1],ls='--',color='#b0b0b0')
        for case,c,name,m in [('noise',teal,'Noise','o'),('drift',blue,'+ Drift','s'),('severe',orange,'Severe','^')]:
            data=[r for r in coverage if r['case']==case]
            axes[1].plot([float(r['nominal']) for r in data],[float(r['observed']) for r in data],
                         color=c,marker=m,ms=4,label=name,ls={'noise':'-','drift':'--','severe':':'}[case])
        axes[1].set(xlabel='Nominal',ylabel='Observed coverage')
        for ax in axes:
            ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False,handlelength=1,
                      handletextpad=.25,columnspacing=.7,borderaxespad=0)
    else:
        for ax,key,unit in zip(axes,['local','rmse'],['W','U']):
            for m,label,c,mark in controls:
                data=[r for r in rows if r['method']==m and r['case']=='clean']
                ax.plot([float(r['time']) for r in data],[float(r[key]) for r in data],
                        marker=mark,color=c,label=label,ms=4.3,lw=1.55 if m=='pilot' else 1.05, ls='-' if m=='pilot' else '--',mfc=c if m=='pilot' else 'white',mec=c,mew=.95)
            ax.set(xlabel='Acquisition time (s)',ylabel=f'${unit}$ RMSE (meV)',xticks=[30,60,90,120,150,180])
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
    for idx, ax in enumerate(axes):
        ax.text(-.155,1.055,'(a)' if idx==0 else '(b)',transform=ax.transAxes,fontsize=8.5,ha='left',va='bottom',color='black')
    fig.savefig(path,dpi=320)
    plt.close(fig)

def profiles(path):
    """Experimental z profiles and a single full measured scan line, all samples."""
    fig,axes=plt.subplots(1,2,figsize=(WIDTH,1.86))
    fig.subplots_adjust(left=.075,right=.983,bottom=.29,top=.75,wspace=.32)
    with h5py.File(DATA) as raw, h5py.File('runs/gate.h5') as gate:
        for site,label,color,style in [('Co','Co',teal,'-'),('L2','L2',orange,'--'),('Au','Au',ink,':')]:
            axes[0].plot(raw['z'][:],gate['df_'+site][:],color=color,label=label,lw=1.3,ls=style)
        for i,color,style in zip((0,100,400),(ink,teal,orange),('-','--',':')):
            axes[1].plot(raw['x'][:],raw['FrequencyShift'][100,:,i],color=color,label=f'{i//100} Å',lw=1.2,ls=style)
    for ax,label,limit in zip(axes,[r'Relative $z$ (Å)',r'$x$ (Å) at $y$ = 10 Å'],[30,20]):
        ax.set(xlabel=label,ylabel=r'$\mathrm{\Delta}f$ (Hz)',xlim=(0,limit),yticks=[-6,-4,-2,0])
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False,
                  handlelength=1.3,handletextpad=.35,columnspacing=1,borderaxespad=0)
    fig.savefig(path,dpi=320)
    plt.close(fig)

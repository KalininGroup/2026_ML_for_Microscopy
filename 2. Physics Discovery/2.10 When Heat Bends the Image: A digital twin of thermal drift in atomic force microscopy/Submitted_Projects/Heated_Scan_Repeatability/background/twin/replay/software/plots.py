"""Render sealed numeric outputs only. All figures are explicitly labeled simulations."""
from pathlib import Path
import os,tempfile
import numpy as np

INK='#102d3c';MUTED='#486273';GRID='#dfe6e7';TEAL='#06736e'
BLUE='#245b9c';RED='#c44730';GOLD='#a7730a';PLUM='#7a4591'
COLORS=[TEAL,RED,BLUE,PLUM]
PAPER='#fafbf8'

def title(fig,kicker,headline,detail):
    fig.text(.058,.958,kicker,fontsize=10.8,color=TEAL,fontweight='bold',va='top')
    fig.text(.057,.91,headline,fontsize=22,fontweight='bold',va='top',color=INK)
    fig.text(.058,.855,detail,fontsize=11.2,va='top',color=MUTED)

def lines(ax,t,items,ylab,heading,shade=None,scan=None):
    ax.set_facecolor('#ffffff')
    if shade:ax.axvspan(*shade,color='#f5e6bd',lw=0,alpha=.65)
    if scan:
        for edge in scan:ax.axvline(edge,color=MUTED,ls=':',lw=1.15)
    for label,data,color,style in items:
        ax.plot(t,data,c=color,ls=style,lw=1.9,label=label)
    lo,hi=ax.get_ylim();ax.set_ylim(lo-(hi-lo)*.035,hi+(hi-lo)*.22)
    ax.set_title(heading,loc='left',fontsize=13,color=INK,fontweight='bold',pad=11)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#9db2b7')
    ax.yaxis.grid(color=GRID,lw=.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylab,color=MUTED)
    ax.tick_params(labelsize=9,colors=MUTED)
    x0,x1=t[0],t[-1]
    ax.set_xlim(x0,x1);ax.set_xticks(np.linspace(x0,x1,9))
    ax.set_xlabel('Time (s)',color=MUTED)
    ax.legend(loc='upper center',ncol=min(4,len(items)),frameon=False,
              labelcolor=INK,fontsize=9.5,columnspacing=1.,handlelength=1.55,handletextpad=.45)

def response(plt,label,run):
    h,_,s,c=run
    t=h['time_s'];a,b=s['plateau_start_s'],s['plateau_end_s']
    acquisition=(s['first_pixel_s'],s['last_pixel_s'])
    fig=plt.figure(figsize=(14,9),facecolor=PAPER)
    title(fig,'AFM   /   FORWARD SIMULATION      •      PROGRAMME '+label,
          f"Thermal response during a {b-a} s hold",
          f"Temperature rises relative to {c['ambient_C']} °C. Gold band = programmed hold. Dotted lines mark first and last pixel times.")
    ax=fig.subplots(2,2);fig.subplots_adjust(left=.072,right=.968,top=.765,bottom=.112,wspace=.205,hspace=.50)
    def draw(i,j,items,y,tag):lines(ax[i,j],t,items,y,tag,(a,b),acquisition)
    draw(0,0,[('Stage',h['stage_K'],INK,'--'),('Holder mean',h['holder_mean_K'],TEAL,'-'),
              ('Head',h['head_K'],RED,'-'),('Mount',h['mount_K'],BLUE,'-')],
         'Rise (K)','A    Thermal state')
    draw(0,1,[(q,h['sensor_'+q+'_K'],col,ls) for q,col,ls in zip(c['sensors'],COLORS,['-','--','-.',':'])],
         'Indicated rise (K)','B    Delayed holder sensors')
    draw(1,0,[('X',h['dx_nm'],TEAL,'-'),('Y',h['dy_nm'],BLUE,'-')],
         'Displacement (nm)','C    Lateral drift')
    draw(1,1,[('Z',h['dz_nm'],RED,'-')],'Height offset (nm)','D    Vertical drift')
    fig.text(.058,.028,'Corner sensors are read at 1 Hz. Motion is evaluated at each pixel time. These are simulated responses without drift correction.',fontsize=10,color=MUTED)
    return fig

def maps(plt,runs,components):
    rows=len(runs)
    titles=['Lateral contribution','Vertical contribution','Signed height error'] if components else ['Reference surface','Timed raster','Signed height error']
    keys=['lateral_effect_nm','vertical_effect_nm','difference_nm'] if components else ['reference_nm','distorted_nm','difference_nm']
    vmax=max(np.max(np.abs(mp[k])) for h,mp,m,c in runs.values() for k in (keys if components else keys[-1:]))
    vmax=max(vmax,1e-6)
    lower=min(np.min(mp[k]) for h,mp,m,c in runs.values() for k in keys[:2])
    upper=max(np.max(mp[k]) for h,mp,m,c in runs.values() for k in keys[:2])
    if upper<=lower:upper=lower+1e-6
    inches=10.8 if rows==2 else 7.3
    fig=plt.figure(figsize=(14.7,inches),facecolor=PAPER)
    label='How the two forms of drift add' if components else 'One fixed surface, sampled while the tip drifts'
    note=('Same signed scale for all maps. Lateral resampling plus the vertical offset gives the error at each pixel.'
          if components else 'Reference and raster use the same height scale. The signed error is the recorded height minus the reference.')
    title(fig,'AFM   /   FORWARD SIMULATION      •      IMAGE FORMATION',label,note)
    x0=[.132,.399,.698]
    width=.23
    height=width*14.7/inches
    bottoms=[.465,.082] if rows==2 else [.193]
    fig.text(.027,.02,'All heights in nm. Positions in µm. The scan advances from the bottom row to the top. No plane has been removed.',
             color=MUTED,fontsize=10)
    for row,(lab,(h,mp,measure,setup)) in enumerate(runs.items()):
        base=bottoms[row]
        pitch=setup['pitch_nm']/1000
        ny,nx=mp['time_s'].shape
        extent=(-nx*pitch/2,nx*pitch/2,-ny*pitch/2,ny*pitch/2)
        summary=measure['height_rms_nm']
        fig.text(.021,base+.67*height,'Run '+lab if lab!='custom' else 'Input',color=TEAL,fontweight='bold',fontsize=13)
        fig.text(.021,base+.55*height,f"{measure['hold_duration_s']} s hold",color=INK,fontsize=10)
        fig.text(.021,base+.38*height,'Error RMS',color=MUTED,fontsize=9)
        fig.text(.021,base+.31*height,f'{summary:.2f} nm',color=INK,fontweight='bold',fontsize=10)
        for col,key in enumerate(keys):
            ax=fig.add_axes([x0[col],base,width,height],facecolor=PAPER)
            signed=components or col==2
            im=ax.imshow(mp[key],origin='lower',extent=extent,interpolation='nearest',aspect='equal',
                         cmap='RdBu_r' if signed else 'magma',vmin=-vmax if signed else lower,vmax=vmax if signed else upper)
            ax.tick_params(labelsize=8,colors=MUTED,length=2.5,pad=3)
            ax.set_xticks([-.8*extent[1],0,.8*extent[1]])
            ax.set_yticks([-.8*extent[3],0,.8*extent[3]] if col==0 else [])
            def fmt(q,_):return f'{q:.2g}'
            ax.xaxis.set_major_formatter(fmt);ax.yaxis.set_major_formatter(fmt)
            for edge in ax.spines.values():edge.set_visible(False)
            if row==0:ax.set_title(titles[col],fontweight='bold',fontsize=12.5,loc='left',pad=9,color=INK)
            if row==rows-1:ax.set_xlabel('X (µm)',fontsize=9.5,color=MUTED,labelpad=1)
            if col==0:ax.set_ylabel('Y (µm)',fontsize=9.5,color=MUTED,labelpad=1)
            if col==2 or (col==1 and not components):
                cax=fig.add_axes([x0[col]+width+.009,base,.0095,height])
                bar=fig.colorbar(im,cax=cax,ticks=np.linspace(-vmax,vmax,5) if signed else np.linspace(lower,upper,5))
                bar.outline.set_visible(False);bar.ax.tick_params(colors=MUTED,labelsize=8,length=0)
                bar.ax.yaxis.set_major_formatter(lambda q,_:f'{q:.3g}')
    return fig

def cross(plt,runs):
    a,b=runs['A'],runs['B']
    t=a[0]['time_s']
    fig=plt.figure(figsize=(14,9),facecolor=PAPER)
    title(fig,'AFM   /   PAIRED SIMULATION      •      HOLD DURATION',
          'What changes when the stage holds for 48 s longer?',
          'Same surface, mount, sensor dynamics, peak temperature and scan timing. Shaded interval = delay before cooling begins in B.')
    ax=fig.subplots(2,2)
    fig.subplots_adjust(left=.075,right=.965,top=.765,bottom=.115,hspace=.51,wspace=.204)
    for axis,(key,name,unit) in zip(ax.ravel(),[('stage_K','A    Prescribed temperature','Rise (K)'),
                                             ('dx_nm','B    X displacement','Displacement (nm)'),
                                             ('dy_nm','C    Y displacement','Displacement (nm)'),
                                             ('dz_nm','D    Z displacement','Displacement (nm)')]):
        series=[('A · 64 s hold',a[0][key],TEAL,'-'),('B · 112 s hold',b[0][key],RED,'--')]
        lines(axis,t,series,unit,name,(112,160),(96,256))
    fig.text(.058,.028,'Dotted lines mark the 96–256 s scan. The same device appears twice. No independent instrument or experimental validation is implied.',
             color=MUTED,fontsize=10)
    return fig

def reports(runs,out):
    """Both demonstrations share plot scales on the image comparisons."""
    with tempfile.TemporaryDirectory(prefix='afm-plot-') as cache:
        os.environ['MPLCONFIGDIR']=cache
        import matplotlib as mpl
        mpl.use('Agg')
        from matplotlib import pyplot as plt
        mpl.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':True,
                            'svg.fonttype':'none','svg.hashsalt':'afm-forward-v1','text.color':INK,
                            'axes.labelsize':10,'figure.dpi':110,'savefig.dpi':145})
        names=[]
        def save(fig,name):
            try:
                for ext in ('png','svg'):
                    file=out/(name+'.'+ext)
                    if file.exists() or file.is_symlink():raise FileExistsError('New plots only')
                    meta={'Date':None} if ext=='svg' else {'Software':'AFM thermal simulation'}
                    fig.savefig(file,metadata=meta,facecolor=PAPER)
                    names.append(file.name)
            finally:plt.close(fig)
        for label,run in runs.items():save(response(plt,label,run),'response-'+label)
        save(maps(plt,runs,False),'height-maps')
        save(maps(plt,runs,True),'height-components')
        if len(runs)==2:save(cross(plt,runs),'compare')
        return names

"""Secondary illustration of stored thermal states. No numerical solve or instrumentation."""
from pathlib import Path
import argparse, os, hashlib, json, tempfile, math
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(value):
    if not value:raise ValueError('Incomplete or mismatched numerical example.')
def check(folder,name):
    for line in (folder/name).read_text().splitlines():
        h,rel=line.split('  ',1)
        p=folder/rel
        require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(folder.resolve()) and sha(p)==h)

def endpoint(root,key):
    folder=root/key
    check(folder,'numeric.sha256')
    s=json.loads((folder/'metrics.json').read_text())
    t=int(s['plateau_end_s'])
    with np.load(folder/'response.npz',allow_pickle=False) as h:
        require(t=={'A':112,'B':160}[key] and h['stage_K'][t]==10)
        return dict(t=t,grid=h['state_rise_K'][t,:36].reshape(4,9),head=float(h['head_K'][t]),
                    sensors=np.array([h['sensor_'+q+'_K'][t] for q in ['SW','SE','NW','NE']]),
                    L=float(h['support_left_K'][t]),R=float(h['support_right_K'][t]),x=float(h['dx_nm'][t]))
def show(src,out):
    require(out.parent.is_dir() and not out.exists() and not out.is_symlink() and
            not out.resolve().is_relative_to(src.resolve()))
    check(src,'pair.sha256')
    a,b=endpoint(src,'A'),endpoint(src,'B')
    out.mkdir()
    dx=b['x']-a['x']
    sensors=b['sensors']-a['sensors']
    gap=lambda v:v['L']-v['R']
    bend=15*(gap(b)-gap(a))
    facts=dict(type='Post hoc plateau endpoint decomposition for illustrative paired histories only.',
            t_A=a['t'],t_B=b['t'],sensor_changes_K=sensors.tolist(),
            holder_mean_change_K=float((b['grid']-a['grid']).mean()),
            x_change_nm=dx,left_minus_right_x_contribution_nm=bend,residual_x_contribution_nm=dx-bend,
            numerical_pair=sha(src/'pair.sha256'))
    with (out/'hold-facts.json').open('x') as f:json.dump(facts,f,indent=2)
    with tempfile.TemporaryDirectory() as cache:
        os.environ['MPLCONFIGDIR']=cache
        import matplotlib as mpl
        mpl.use('Agg')
        from matplotlib import pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'thermal-hover-v1'})
        ink='#102d3c';muted='#486273';teal='#05706f';paper='#fafbf8'
        fig=plt.figure(figsize=(15,8.5),facecolor=paper)
        def txt(x,y,s,size=11,col=ink,weight='regular',align='left'):
            fig.text(x,y,s,ha=align,va='center',fontsize=size,color=col,fontweight=weight)
        txt(.055,.947,'AFM    /    SIMULATED HOLDER    •    END OF EACH HOLD',11,teal,'bold')
        txt(.054,.886,'The stage holds at +10 K. The tip keeps drifting.',21,ink,'bold')
        txt(.055,.83,'A and B share one instrument. The largest change on any of the four holder sensors is '
            f'{max(abs(sensors)):.3f} K between these endpoints.',12,muted)
        cmap=LinearSegmentedColormap.from_list('rise',['#f1ddb3','#ef9c64','#a3333f'])
        lower=math.floor(10*min(a['grid'].min(),b['grid'].min()))/10
        upper=math.ceil(10*max(a['grid'].max(),b['grid'].max()))/10
        for key,r,left in [('A',a,.055),('B',b,.532)]:
            sub=f"{key}   /   {r['t']-48} s hold   ·   t = {r['t']} s"
            txt(left,.752,sub,13,ink,'bold')
            txt(left+.412,.752,f"Mean {r['grid'].mean():.2f} K",11,muted,'regular','right')
            ax=fig.add_axes([left,.386,.412,.337])
            im=ax.imshow(r['grid'],origin='lower',vmin=lower,vmax=upper,cmap=cmap,interpolation='nearest',aspect='equal')
            for x in range(8):ax.axvline(x+.5,color=paper,lw=2)
            for y in range(3):ax.axhline(y+.5,color=paper,lw=2)
            for color,label,sites in [(ink,'L',(1,2,10,11,19)),(teal,'R',(16,24,25,33,34))]:
                for i in sites:
                    ax.text(i%9,i//9,label,fontsize=9,ha='center',va='center',fontweight='bold',color='white',
                        bbox=dict(boxstyle='circle,pad=.31',facecolor=color,edgecolor='white',linewidth=1))
            for i,label,v in zip((0,8,27,35),('SW','SE','NW','NE'),r['sensors']):
                ax.text(i%9,i//9,label+f'\n{v:.2f}',ha='center',va='center',fontsize=10,color=ink,fontweight='bold',
                    bbox=dict(boxstyle='round,pad=.44',facecolor=paper,edgecolor=ink,linewidth=1.2))
            ax.set_axis_off()
        cax=fig.add_axes([.061,.348,.205,.015])
        cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=(lower,(lower+upper)/2,upper))
        cb.outline.set_visible(False);cb.ax.tick_params(length=0,labelsize=9,colors=muted)
        txt(.292,.352,'Cell rise (K)     •     White boxes show delayed sensor readings (K).     L / R mark support contacts.',10.3,muted)
        for x,label,fmt in [(.058,'Left support',lambda r:f"{r['L']:.2f} K"),
                            (.232,'Right support',lambda r:f"{r['R']:.2f} K"),
                            (.409,'Left − right',lambda r:f"{gap(r):.2f} K"),
                            (.589,'Scanner head',lambda r:f"{r['head']:.2f} K"),
                            (.771,'X displacement',lambda r:f"{r['x']:.1f} nm")]:
            txt(x,.256,label,10.7,muted,'bold')
            txt(x,.212,fmt(a)+'  →  '+fmt(b),13.6,teal,'bold')
        fig.add_artist(plt.Line2D([.055,.944],[.16,.16],color='#b4c7c5',lw=.95))
        txt(.055,.119,f"The simulated X displacement changes by {dx:+.2f} nm. The model’s support difference contributes {bend:+.2f} nm at 15 nm/K.",12,ink,'bold')
        txt(.055,.065,'Fixed thermal coefficients and a static specimen. The two endpoints occur at different scan rows. This is a model decomposition, not laboratory evidence.',10,muted)
        for ext in ('png','svg'):
            fig.savefig(out/('hold.'+ext),dpi=145,metadata={'Date':None} if ext=='svg' else {'Software':'AFM thermal simulation'})
        plt.close(fig)
    with (out/'hold.sha256').open('x') as f:
        for n in ('hold.png','hold.svg','hold-facts.json'):print(sha(out/n),n,sep='  ',file=f)
    check(out,'hold.sha256')
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    show(a.results,a.out)

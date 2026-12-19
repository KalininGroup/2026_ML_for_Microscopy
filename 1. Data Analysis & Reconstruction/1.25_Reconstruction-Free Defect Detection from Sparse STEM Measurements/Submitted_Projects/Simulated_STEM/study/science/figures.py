"""Redraw both figures with local aggregate CSV files, offline. No study data or model code."""
from pathlib import Path
import argparse, csv, hashlib, os, tempfile

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
TEAL,AMBER,RED='#006e77','#b14d1f','#983f55'
INK,TEXT,MUTE,GRID='#102c38','#334f5b','#516a74','#d5dfe1'
BAND='#e9f3f3'

def read(name):
    with (DATA/'receipts.csv').open(newline='',encoding='utf8') as f:
        matches=[r for r in csv.DictReader(f) if r['study']+'/'+r['table']==name]
    if len(matches)!=1: raise ValueError('Missing or ambiguous receipt '+name)
    p=DATA/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=matches[0]['sha256']:
        raise ValueError('Unexpected input bytes for '+name)
    with p.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))

def one(rows,**keys):
    out=[r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
    if len(out)!=1:raise ValueError('Expected one record for '+str(keys))
    return out[0]

def word(fig,x,y,text,size,weight='normal',color=INK,**kwargs):
    fig.text(x,y,text,fontsize=size,fontweight=weight,color=color,va='center',**kwargs)

def rule(fig,x1,x2,y):
    fig.add_artist(Line2D([x1,x2],[y,y],color=GRID,linewidth=1.1,transform=fig.transFigure))

def frame(i,label,title):
    fig=plt.figure(figsize=(16,9.6),facecolor='white')
    word(fig,.055,.949,'1.25   /   SPARSE STEM     •     '+label,12.4,'bold',TEAL)
    word(fig,.945,.949,'FIG.  '+i,12.4,'bold',MUTE,ha='right')
    word(fig,.055,.878,title,25,'bold')
    rule(fig,.055,.945,.824)
    return fig

def axes(fig,bbox):
    a=fig.add_axes(bbox)
    a.tick_params(length=0,pad=7,labelsize=12.4,colors=TEXT)
    a.spines[['left','right','top']].set_visible(False)
    a.spines['bottom'].set_color(GRID)
    a.grid(axis='y',color=GRID,lw=.95)
    a.set_axisbelow(True)
    return a

def legend(fig,x,y,items):
    for label,c,m,style,dx in items:
        fig.add_artist(Line2D([x,x+.028],[y,y],lw=2.3,marker=m,markevery=[0],mfc='white' if m=='s' else c,
                              mec=c,mew=1.7,ls=style,color=c,ms=6,transform=fig.transFigure))
        word(fig,x+.038,y,label,12.5,'normal',TEXT)
        x+=dx

def sample():
    data=read('cnn/emseek.csv')
    fig=frame('01','ARCHIVED DETECTORS   /   21 EMSEEK SIMULATIONS',
              'Both networks met the pooled targets at 20% sampling')
    word(fig,.055,.775,'Original and noisy views pooled',16.1,'bold')
    word(fig,.548,.775,'Added read noise alone',16.1,'bold')
    word(fig,.055,.733,'20% was the first passing fraction for each method.',12.5,'normal',MUTE)
    word(fig,.548,.733,'Neither path passes at any tested fraction.',12.5,'normal',MUTE)
    xp=[10.,15.,17.5,20.,25.]
    for i,(stress,x) in enumerate([('pooled',.098),('read_noise',.587)]):
        for j,(metric,target,ticks,span) in enumerate([
                ('precision',90,[88,90,92,94],(86,95)),
                ('recall',75,[20,40,60,75,90],(10,100))]):
            y=.49 if j==0 else .223
            a=axes(fig,[x,y,.354,.205])
            a.set_xlim(9.15,25.85);a.set_ylim(*span)
            a.set_xticks(xp,labels=['10','15','17.5','20','25'] if j else ['']*5)
            a.set_yticks(ticks,labels=[str(v)+'%' for v in ticks])
            a.set_ylabel(metric.capitalize(),labelpad=8,color=INK,fontsize=12.2,fontweight='bold')
            a.axvspan(19.32,20.68,facecolor=BAND,zorder=0)
            a.axhline(target,color=MUTE,ls=(0,(2,2)),lw=1.6,zorder=1.6)
            for m,c,s,marker in [('local_marked',AMBER,(0,(4,2)),'s'),('direct',TEAL,'-','o')]:
                pts=[one(data,model=m,percent=p,stress=stress) for p in xp]
                a.plot(xp,[100*float(v[metric]) for v in pts],color=c,lw=2.5,
                       marker=marker,ms=9 if marker=='s' else 6.3,ls=s,
                       mec=c,mew=1.8 if marker=='s' else 1.0,mfc='white' if marker=='s' else c,zorder=3)
            if j:a.set_xlabel('Sampled pixels (%)',labelpad=5,fontsize=12.2,color=TEXT)
    legend(fig,.069,.111,[('Direct CNN',TEAL,'o','-',.153),
           ('Local completion + CNN',AMBER,'s','--',.246),
           ('90% precision, 75% recall',MUTE,None,':',.16)])
    p,q=[100*float(one(data,percent=20.,stress='read_noise',model=m)['precision']) for m in ('direct','local_marked')]
    word(fig,.946,.111,f'Noisy precision at 20%     {p:.2f}%   /   {q:.2f}%',13.1,'bold',INK,ha='right')
    rule(fig,.055,.945,.079)
    word(fig,.055,.043,'Same measured pixels per pair. The two views share each parent. All warm median readouts were below 100 ms. Curves join tested fractions only.',11.6,'normal',MUTE)
    word(fig,.055,.018,'Masked EMSeek data from Chen, Yuan & You. Simulations by Lee et al., Zenodo 7696721 (CC BY 4.0). See ATTRIBUTION.md.',10.4,'normal',MUTE)
    return fig

def tradeoff():
    times=read('timing/times.csv')
    gains=one(read('timing/contrasts.csv'),clock='wall_ms',first='D',second='C')
    rows=read('confirmation/summary.csv')
    def result(arm,rule):
        return one(rows,fraction=20,rule=rule,condition='pooled',band='all',arm=arm)
    def delta(key,rule='continuous'):
        return int(result('direct',rule)[key])-int(result('completed',rule)[key])
    dh=delta('hits');df=delta('false_calls');neutral=dh/df
    fig=frame('02','PHYSICAL READERS   /   209,715 ADDRESSES PER FIELD',
              'Direct scoring ran faster and suggested more inspections')
    word(fig,.055,.773,'A    Processing time',16.3,'bold')
    word(fig,.535,.773,'B    Cost of a false inspection',16.3,'bold')
    word(fig,.055,.727,'48 simulated fields  ·  median of field medians',12.6,'normal',MUTE)
    word(fig,.535,.727,'Separate 564-field simulation  ·  both views pooled',12.6,'normal',MUTE)
    a=axes(fig,[.094,.317,.35,.345])
    a.grid(False);a.grid(axis='x',color=GRID,lw=1.05)
    a.set_ylim(-.60,4.28);a.set_xlim(0,185)
    a.set_yticks([]);a.set_xticks([0,50,100,150])
    a.set_xlabel('Full software time per field (ms)',labelpad=8,color=TEXT,fontsize=12.3)
    a.axvline(100,lw=1.5,ls=(0,(2,2)),color=MUTE)
    a.text(102,3.94,'100 ms target',color=MUTE,fontsize=11.6,va='center')
    for y,name in ((3.94,'Original'),(1.51,'Optimized')):
        a.text(0,y,name,fontsize=12.6,fontweight='bold',color=INK,va='center')
    for cell,y in zip('ABCD',[3.23,2.52,.79,.08]):
        v=float(one(times,clock='wall_ms',cell=cell)['parent_median'])
        color=TEAL if cell in ('A','C') else AMBER
        a.barh(y,v,height=.52,color=color)
        a.text(v+2.5,y,f'{v:.2f}',fontsize=12.5,va='center',color=INK,fontweight='bold')
    legend(fig,.093,.209,[('Direct',TEAL,None,'-',.132),('Completion first',AMBER,None,'-',.2)])
    b=axes(fig,[.589,.317,.349,.345]);b.set_xlim(0,4);b.set_ylim(-830,940)
    b.set_xticks([0,1,2,3,4]); b.set_yticks([-600,-300,0,300,600],labels=['−600','−300','0','+300','+600'])
    b.set_xlabel('Cost per false call in correct-hit equivalents',fontsize=12.2,color=TEXT,labelpad=8)
    b.set_ylabel('Net gain from direct scoring',fontsize=12,color=INK,labelpad=7)
    b.axhline(0,color=MUTE,lw=1.1)
    b.axvline(neutral,color=MUTE,ls=(0,(2,2)),lw=1.25)
    for x1,x2,color in [(0,neutral,TEAL),(neutral,4,AMBER)]:
        b.plot([x1,x2],[dh-x1*df,dh-x2*df],lw=3,color=color,solid_capstyle='round')
    b.scatter([neutral],[0],s=65,color=INK,zorder=4)
    b.text(.15,822,'Direct favored',fontsize=12.4,va='center',color=TEAL,fontweight='bold')
    b.text(3.95,-740,'Completion favored',fontsize=12.3,va='center',ha='right',color=AMBER,fontweight='bold')
    b.text(neutral+.09,184,f'Tie at {neutral:.2f}',fontsize=12.5,va='center',color=INK,fontweight='bold')
    word(fig,.589,.209,f'Direct gain = {dh:,} extra hits − {df:,} extra false calls × cost',12.2,'bold',TEXT)
    rule(fig,.055,.945,.167)
    word(fig,.055,.126,f'After optimization, direct saved {float(gains["difference_ms"]):.2f} ms.',14,'bold')
    word(fig,.055,.078,f'Paired 95% range {float(gains["diff_low"]):.2f}–{float(gains["diff_high"]):.2f} ms on one Mac.',12,'normal',MUTE)
    word(fig,.055,.042,'Includes registration. Excludes acquisition and scan motion.',11.9,'normal',MUTE)
    word(fig,.535,.126,f'Direct proposed {delta("calls"):,} more inspections.',14,'bold')
    word(fig,.535,.078,f'At exactly 150 reviews per view, completion found {-delta("hits","top150")} more hits.',11.9,'normal',MUTE)
    word(fig,.535,.042,'The cost model omits processing time and rewards every hit equally.',11.9,'normal',MUTE)
    return fig

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path,help='Fresh output directory')
    p.add_argument('--dpi',type=int,default=150,choices=(75,100,120,150,200,300))
    args=p.parse_args()
    if not __debug__:p.error('Run with assertions enabled')
    args.out.mkdir(exist_ok=False,parents=True)
    with tempfile.TemporaryDirectory() as cache:
        os.environ['MPLCONFIGDIR']=cache
        import matplotlib
        matplotlib.use('Agg')
        global plt, Line2D
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
            'svg.fonttype':'path','svg.hashsalt':'sparse-stem-2026-december'})
        for name, fn in [('sampling',sample),('tradeoff',tradeoff)]:
            f=fn()
            f.savefig(args.out/(name+'.png'),dpi=args.dpi,metadata={'Software':'Matplotlib'})
            f.savefig(args.out/(name+'.svg'),metadata={'Date':None,'Creator':'Matplotlib'})
            plt.close(f)
            print('Wrote',name+'.png',name+'.svg')
if __name__=='__main__':main()

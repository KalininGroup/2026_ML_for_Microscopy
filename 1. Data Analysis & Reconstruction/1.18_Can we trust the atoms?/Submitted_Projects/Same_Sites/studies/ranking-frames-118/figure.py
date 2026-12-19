"""Error against retained coverage on the ten frames, from results.json. NumPy and Matplotlib. Usage: python -E -B figure.py"""
import json,os
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
here=Path(__file__).resolve().parent;Z=json.loads((here/'results.json').read_text())
INK,SUB,BLUE,ORANGE,GREEN='#191919','#666666','#257de0','#f47230','#2f9e6e'
FONT='DejaVu Sans'
for d in(os.path.join(os.environ.get('LOCALAPPDATA',''),'Microsoft','Windows','Fonts'),os.path.join(os.environ.get('WINDIR','C:/Windows'),'Fonts')):
    for f in sorted(Path(d).glob('FAUSansOffice-*.ttf')) if d and Path(d).is_dir() else []:
        fm.fontManager.addfont(str(f));FONT=fm.FontProperties(fname=str(f)).get_name()
plt.rcParams.update({'font.family':[FONT,'DejaVu Sans'],'font.size':12,'axes.edgecolor':'#bbbbbb','axes.labelcolor':INK,'xtick.color':SUB,'ytick.color':SUB,'text.color':INK,
    'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':13,'axes.titleweight':'bold','axes.titlelocation':'left'})
fig,ax=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw=dict(left=.075,right=.985,top=.9,bottom=.15,wspace=.2))
for a,key,stat,title,yl,top in((ax[0],'curve','all','a  All measurable spacings (%d)','Mean loss of retained spacings (px)',.7),(ax[1],'curve_real','real_only','b  Matched to references only (%d)','Mean error of retained spacings (px)',.35)):
    c=Z[key];x=[100*v for v in c['coverage']];rnd=c['evidence'][-1]
    a.axhline(rnd,color=SUB,lw=1.2,ls='--');a.text(70,rnd+(-top*.012 if key=='curve' else top*.012),'no ranking',color=SUB,fontsize=10.5,va='top' if key=='curve' else 'bottom',ha='center')
    a.plot(x,c['oracle'],color='#bbbbbb',lw=1.5);a.text(52,c['oracle'][len(x)//2]-top*.03,'perfect ranking',color='#999999',fontsize=10.5,va='top')
    for n,col,lab in(('confidence',ORANGE,'Lower endpoint confidence'),('margin',GREEN,'Cutoff margin'),('evidence',BLUE,'Evidence score')):a.plot(x,c[n],color=col,lw=2,label=lab)
    a.set_title(title%Z[stat]['n']);a.set_xlabel('Spacings retained (%)');a.set_ylabel(yl);a.set_xlim(0,100);a.set_ylim(0,top);a.grid(axis='y',color='#e4e4e4',lw=.8);a.set_axisbelow(True)
ax[1].legend(frameon=False,loc='upper right',fontsize=10.5)
fig.savefig(here/'curves.png',dpi=200);print('written',FONT)

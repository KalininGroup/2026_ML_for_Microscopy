"""Draws figure.png from example.npz and results.json. Usage: python -E -B figure.py [vector.pdf]   (Matplotlib)
With a path it writes a second version with larger type and shorter labels for print, and leaves figure.png alone.
FAUSans Office is used if the machine has it. The font is licensed to FAU and is not stored here."""
import json,os,sys
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
FONT='DejaVu Sans'
for d in(os.path.join(os.environ.get('LOCALAPPDATA',''),'Microsoft','Windows','Fonts'),os.path.join(os.environ.get('WINDIR','C:/Windows'),'Fonts')):
    for f in sorted(Path(d).glob('FAUSansOffice-*.ttf')) if d and Path(d).is_dir() else []:
        fm.fontManager.addfont(str(f));FONT=fm.FontProperties(fname=str(f)).get_name()
here=Path(__file__).resolve().parent;E=np.load(here/'example.npz');R=json.loads((here/'results.json').read_text())['zhang']
BLUE,ORANGE,INK,GREY='#257de0','#f47230','#191919','#888888'
BIG=len(sys.argv)>1;k=1.5 if BIG else 1.
plt.rcParams.update({'font.family':[FONT,'DejaVu Sans'],'font.size':9*k,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(12.4,3.9 if BIG else 3.6));gs=fig.add_gridspec(1,5,width_ratios=[1,1,1,1.05,1.3],wspace=.22 if not BIG else .12,left=.008,right=.992,top=.88,bottom=.2 if not BIG else .24)
S=R['sites']
for n,(a,title,short) in enumerate((('raw','Raw frame','Raw frame'),('starter',"Starter's smoothing",'Starter'),('ensemble','Ensemble, member vote','Ensemble + vote'))):
    ax=fig.add_subplot(gs[n]);ax.imshow(E[a],cmap='gray',vmin=np.percentile(E[a],1),vmax=np.percentile(E[a],99.7));xy=E[a+'_xy'];lab=E[a+'_lab']
    ax.plot(*xy[lab==1].T,'o',mfc='none',mec=BLUE,ms=5*k**.5,mew=1*k**.5);ax.plot(*xy[lab==0].T,'x',color=ORANGE,ms=6*k**.5,mew=1.6*k**.5);ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)
    ax.set_title(('a  ' if n==0 else '')+(short if BIG else title),loc='left',fontsize=9.5*k,weight='bold')
    txt=('%.1f%% of spacings\n%s spurious' if BIG else '%.1f%% of lattice spacings measured\n%s spurious detections')%(S[a]['pairs_percent'],format(S[a]['spurious'],','))
    ax.text(0,-.03,txt,transform=ax.transAxes,va='top',fontsize=8.5*k,color=INK,linespacing=1.35)
if not BIG:fig.text(.01,.02,'o  detection on a column of the 20-frame mean     x  spurious detection     Images: one test frame of the second series (Vasudevan and Duscher, CC BY 4.0). Numbers: the 85 held-out frames of the first series.',fontsize=8,color=GREY)
dx=.035 if not BIG else .055
ax=fig.add_subplot(gs[3]);p=ax.get_position();ax.set_position([p.x0+dx,p.y0,p.width-dx-.005,p.height]);names=('raw','starter','ensemble');lab=('Raw','Starter','Ensemble');x=np.arange(3)
ax.bar(x,[S[a]['spacing_error_px'] for a in names],.56,color=[GREY,BLUE,ORANGE])
for i,a in enumerate(names):ax.text(i,S[a]['spacing_error_px']+.015,'%.2f'%S[a]['spacing_error_px'],ha='center',fontsize=9*k)
ax.set_xticks(x,lab if not BIG else ('Raw','Starter','Ens.'));ax.set_ylabel('Spacing error (px)');ax.set_ylim(0,1.14 if BIG else 1.08);ax.set_title('b  Error of measured spacings' if not BIG else 'b  Spacing error',loc='left',fontsize=9.5*k,weight='bold')
ax=fig.add_subplot(gs[4]);p=ax.get_position();ax.set_position([p.x0+dx,p.y0,p.width-dx-.005,p.height]);c=R['curve'];cov=100*np.array(c['coverage'])
for key,name,col,ls in(('confidence','Starter confidence' if not BIG else 'Confidence',GREY,'-'),('evidence','Evidence score' if not BIG else 'Evidence',BLUE,'-'),('combined','Combined score' if not BIG else 'Combined',ORANGE,'-'),('oracle','Perfect ranking' if not BIG else 'Perfect',INK,':')):
    ax.plot(cov,c[key],color=col,ls=ls,lw=(1.8 if key!='oracle' else 1.2)*k**.5,label=name)
ax.set_xlim(20,100);ax.set_ylim(.3,1.42 if BIG else 1.2);ax.set_xlabel('Spacings retained (%)');ax.set_ylabel('Mean loss of retained (px)' if not BIG else 'Mean loss (px)')
ax.legend(frameon=False,fontsize=(7.4 if BIG else 8)*k,labelspacing=.25,loc='upper left',handlelength=1.4,borderaxespad=.2);ax.set_title('c  Error against coverage' if not BIG else 'c  Ranking',loc='left',fontsize=9.5*k,weight='bold')
if BIG:fig.savefig(sys.argv[1],metadata={'Creator':None,'Producer':None,'CreationDate':None});fig.savefig(str(Path(sys.argv[1]).with_suffix('.png')),dpi=110)
else:fig.savefig(here/'figure.png',dpi=200)
print('written with',FONT)

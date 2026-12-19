"""The front-page figure, rebuilt from saved inputs and results. NumPy, SciPy and Matplotlib only.
Panel A reads the ten saved frames through evidence-118/frames.py. Panel B reruns the starter finder over the cutoff grid
and checks the pooled counts against rule-118/posthoc.json before drawing. Panel C reads the saved simulation results.
Writes hero.svg, hero.png (300 dpi) and hero.json, the numbers drawn. Usage: python -E -B docs/hero.py"""
import sys,json,os
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;ROOT=here.parent/'studies'
sys.path[:0]=[str(ROOT/'evidence-118'),str(ROOT/'app-118')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm
import frames as FR
import app as APP
INK,SUB,GRID,BLUE,ORANGE='#191919','#666666','#e4e4e4','#257de0','#f47230'
# FAUSans Office if the machine has it. The font is licensed to FAU and is not stored here. Text is saved as outlines.
FONT='DejaVu Sans'
for d in(os.path.join(os.environ.get('LOCALAPPDATA',''),'Microsoft','Windows','Fonts'),os.path.join(os.environ.get('WINDIR','C:/Windows'),'Fonts')):
    for f in sorted(Path(d).glob('FAUSansOffice-*.ttf')) if d and Path(d).is_dir() else []:
        fm.fontManager.addfont(str(f));FONT=fm.FontProperties(fname=str(f)).get_name()
plt.rcParams.update({'font.family':[FONT,'DejaVu Sans'],'font.size':9,'svg.fonttype':'path','axes.edgecolor':'#bbbbbb','axes.labelcolor':INK,'xtick.color':SUB,'ytick.color':SUB,'text.color':INK,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':10,'axes.titleweight':'bold','axes.titlelocation':'left'})
J=json.loads((ROOT/'evidence-118'/'frames.json').read_text());OUT={}
fig=plt.figure(figsize=(15.2,5.5));gs=fig.add_gridspec(1,4,width_ratios=[1,1,1.22,1.12],left=.012,right=.988,top=.80,bottom=.2,wspace=.16)
# ---------- A: frame 4, raw and through the starter's smoothing pipeline ----------
F=FR.load();f=F[J['chosen_frame']-1];A=f['arm'];raw_ok,st_ok,first_ok=(A[k]['ok'] for k in('raw','gauss_archived','gauss_first'))
lost=raw_ok&~st_ok;back=lost&first_ok;OUT['A']=dict(frame=J['chosen_frame'],image_id=J['chosen_id'],raw_measurable=int(raw_ok.sum()),lost_by_starter=int(lost.sum()),back_when_filtered_first=int(back.sum()))
assert OUT['A']['lost_by_starter']==7 and OUT['A']['back_when_filtered_first']==6 and OUT['A']['raw_measurable']==47
for k,(arm,img,title) in enumerate((('raw',f['x'],'A  Frame 4, raw'),('gauss_archived',FR.processed(f['x'],'gauss_archived'),"Same frame, starter's smoothing"))):
    a=fig.add_subplot(gs[k]);a.imshow(img,cmap='gray',interpolation='nearest');ok=A[arm]['ok']
    for j,(p,q) in enumerate(f['e']):
        P,Q=f['xy'][p],f['xy'][q]
        if lost[j]:
            a.plot([P[0],Q[0]],[P[1],Q[1]],color=ORANGE,lw=2.6,ls='-' if arm=='raw' else (0,(2,1.6)),solid_capstyle='round',zorder=3)
            if back[j]:a.scatter([(P[0]+Q[0])/2],[(P[1]+Q[1])/2],s=120,facecolors='none',edgecolors=BLUE,linewidths=1.8,zorder=4)
        elif ok[j]:a.plot([P[0],Q[0]],[P[1],Q[1]],color='white',lw=.9,alpha=.55)
    a.set_xticks([]);a.set_yticks([]);a.set_title(title)
    a.text(0,-.03,'%d of %d reference spacings measurable'%(int(ok.sum()),len(ok)),transform=a.transAxes,fontsize=8.5,color=SUB,va='top')
    for s in a.spines.values():s.set_visible(False)
    if k==0:a.legend(handles=[Line2D([],[],color=ORANGE,lw=2.6,label='7 spacings the starter loses after smoothing'),Line2D([],[],marker='o',ls='',mfc='none',mec=BLUE,mew=1.8,ms=9,label='6 of them return when the image is filtered first'),
        Line2D([],[],color='#b5b5b5',lw=1,label='measurable')],loc='upper left',bbox_to_anchor=(0,-.09),frameon=False,fontsize=8.5,handlelength=1.8,ncol=1)
# ---------- B: measurable reference spacings against the cutoff, ten frames ----------
frames=APP.saved_frames();cuts=[t for t in APP.GRID if .1-1e-9<=t<=.3+1e-9];per={arm:np.zeros((len(frames),len(cuts))) for arm in('raw','smoothed')};tot=np.zeros(len(frames));teq=[]
for i,(name,x,xy) in enumerate(frames):
    rows=APP.against_reference(APP.sweep(x,1.0),xy);teq.append(APP.equivalent_cutoff(x,1.0,.25))
    for r in rows:
        if r['cutoff'] in cuts:per[r['arm']][i,cuts.index(r['cutoff'])]=r['measurable'];tot[i]=r['reference_spacings']
P=json.loads((ROOT/'rule-118'/'posthoc.json').read_text())['experimental']['sweep']
for r in P:assert abs(per[r['arm']][:,cuts.index(r['cutoff'])].sum()/tot.sum()-r['measurable'])<1e-12,r      # pooled counts match the stored sweep
rng=np.random.default_rng(118);ix=rng.integers(0,len(frames),(10000,len(frames)));b=fig.add_subplot(gs[2]);OUT['B']=dict(cutoffs=cuts,reference_spacings=int(tot.sum()),bootstrap='10,000 resamples of the ten frames, seed 118')
for arm,col,mk,lab in(('raw',INK,'o','Raw'),('smoothed',BLUE,'s',"Starter's smoothing")):
    y=100*per[arm].sum(0)/tot.sum();bs=100*per[arm][ix].sum(1)/tot[ix].sum(1)[:,None];lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
    b.fill_between(cuts,lo,hi,color=col,alpha=.13,lw=0);b.plot(cuts,y,color=col,lw=2,marker=mk,ms=6,label=lab,zorder=3);OUT['B'][arm]=dict(percent=y.tolist(),lo=lo.tolist(),hi=hi.tolist(),measurable=per[arm].sum(0).astype(int).tolist())
t=float(np.median(teq));first=100*int(first_ok.sum()*0+sum(int(g['arm']['gauss_first']['ok'].sum()) for g in F))/tot.sum();OUT['B']['equivalent_cutoff_median']=t;OUT['B']['equivalent_cutoff_per_frame']=teq;OUT['B']['filtered_first_percent']=first
assert abs(t-.222)<.0015 and sum(int(g['arm']['gauss_first']['ok'].sum()) for g in F)==474
b.axvline(.25,color=SUB,lw=.9,ls=(0,(4,3)));b.text(.2475,75.2,'starter cutoff 0.25',fontsize=8,color=SUB,va='bottom',ha='right')
b.scatter([t],[first],s=95,marker='D',color=ORANGE,edgecolors='white',linewidths=1,zorder=5)
b.annotate('Filtering first at 0.25 is the\nsmoothed pipeline at about %.3f\n(median of ten frames): %.1f%%'%(t,first),(t,first),xytext=(.103,84.2),fontsize=8.2,color=INK,va='center',arrowprops=dict(arrowstyle='-',color=SUB,lw=.8,shrinkB=6))
g25=OUT['B']['raw']['percent'][cuts.index(.25)]-OUT['B']['smoothed']['percent'][cuts.index(.25)];g20=OUT['B']['raw']['percent'][cuts.index(.2)]-OUT['B']['smoothed']['percent'][cuts.index(.2)]
b.text(.279,94.6,'Raw',color=INK,fontsize=8.5,ha='center',fontweight='bold');b.text(.2445,82.6,"Starter's\nsmoothing",color=BLUE,fontsize=8.5,ha='right',va='center',fontweight='bold')
b.set_xlim(.095,.305);b.set_ylim(74,100);b.set_xticks(cuts);b.set_xlabel('Peak cutoff');b.set_ylabel('Reference spacings measurable (%)');b.grid(axis='y',color=GRID,lw=.6);b.set_axisbelow(True)
b.set_title('B  Ten frames, 514 reference spacings');b.text(0,-.2,'Gap to raw at the same cutoff: %.1f points at 0.20, %.1f at 0.25.\nBands: 95%% bootstrap over the ten frames. Uses reference labels.'%(g20,g25),transform=b.transAxes,fontsize=8.5,color=SUB,va='top')
# ---------- C: imposed against recovered displacement at 3.1 nm ----------
S=json.loads((ROOT/'evidence-118'/'simulation.json').read_text());R=json.loads((ROOT/'physics-118'/'results.json').read_text())['gains']['opp10'];c=fig.add_subplot(gs[3]);d=S['imposed_pm'];OUT['C']=dict(plane_nm=S['nm'][0],imposed_pm=d)
c.plot([0,22],[0,22],color=INK,lw=.9,ls=(0,(4,3)));c.text(15.2,16.9,'ideal',fontsize=8,color=SUB,rotation=41,ha='center',va='center')
for key,col,mk,lab in(('joint',BLUE,'o','Ti and O together'),('Ti',ORANGE,'s','Ti only, O fixed')):
    v=[S['thermal'][key][str(q)] for q in d];y=np.array([q['recovered_pm'][0] for q in v]);lo=np.array([q['lo_pm'][0] for q in v]);hi=np.array([q['hi_pm'][0] for q in v])
    c.errorbar(d,y,yerr=[y-lo,hi-y],color=col,lw=2,marker=mk,ms=6.5,capsize=3,label=lab,zorder=3);OUT['C'][key]=dict(recovered_pm=y.tolist(),lo_pm=lo.tolist(),hi_pm=hi.tolist())
o=[10*R[k][0] for k in('mean','lo','hi')];c.errorbar([10],[o[0]],yerr=[[o[0]-o[1]],[o[2]-o[0]]],color=INK,marker='^',ms=7.5,capsize=3,ls='',label='Ti against O, one case',zorder=4);OUT['C']['opposed_10pm']=dict(recovered_pm=o[0],lo_pm=o[1],hi_pm=o[2])
c.set_xlim(0,22);c.set_ylim(0,22);c.set_xticks([0,5,10,20]);c.set_yticks([0,5,10,15,20]);c.set_xlabel('Imposed Ti displacement (pm)');c.set_ylabel('Recovered displacement (pm)');c.grid(color=GRID,lw=.6);c.set_axisbelow(True)
c.legend(loc='upper left',frameon=False,fontsize=8.5,handletextpad=.4);c.set_title('C  Simulated SrTiO₃, 3.1 nm, with thermal motion')
note='Unfiltered, noiseless multislice.\n4 phonon configurations × 4 blocks.'
cv=ROOT/'convergence-118'/'results.json'
if cv.exists():
    V=json.loads(cv.read_text());g=V['convergence']['by_configs'];D=V['defocus'];inner=[k for k in('-4','-2','+0','+2','+4') if D['D1_readout_valid'][k]];gg=[D['by_defocus_nm'][k]['Ti']['mean'][0] for k in inner]
    note='Unfiltered, noiseless multislice. Ti-only gain at 10 pm:\n%.2f with 4 phonon configurations per block, %.2f with 32.\n%.2f to %.2f for defocus within ±4 nm.'%(g['4']['mean'][0],g['32']['mean'][0],min(gg),max(gg))
    OUT['C']['annotation']=dict(gain_4=g['4']['mean'][0],gain_32=g['32']['mean'][0],defocus_within_4nm=[min(gg),max(gg)],C1_converged=V['convergence']['C1_converged'])
c.text(0,-.2,note,transform=c.transAxes,fontsize=8.5,color=SUB,va='top')
fig.suptitle('Same Sites: a fixed cutoff is a different cutoff after smoothing',x=.012,y=.955,ha='left',fontsize=15,fontweight='bold',color=INK)
fig.text(.012,.875,'Challenge 1.18. Ten experimental STEM frames (ParticleLocSeg, CC BY 4.0) with fitted references, and an abTEM simulation with known displacements. Experimental numbers are agreement with fitted references.',fontsize=9,color=SUB)
fig.savefig(here/'hero.svg',facecolor='white',metadata={'Date':None});fig.savefig(here/'hero.png',dpi=300,facecolor='white',metadata={'Software':None});plt.close(fig)
(here/'hero.json').write_text(json.dumps(OUT,indent=1));print('hero figure written, font:',FONT)
print('A',OUT['A']);print('B raw %',[round(v,1) for v in OUT['B']['raw']['percent']],'smoothed %',[round(v,1) for v in OUT['B']['smoothed']['percent']],'equivalent cutoff %.3f'%t)

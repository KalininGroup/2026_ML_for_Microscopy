"""Typeset the frozen two-page account. Run after checks.py."""
from figures import *
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.ticker import NullLocator
W,Hh=612,792
def text(x,y,s,size=10,b=False,c=ink,ha='left'):
    return f.text(x/W,1-y/Hh,s,fontsize=size,ha=ha,va='top',weight='bold' if b else 'normal',color=c)
def rect(x,y,w,h,c):f.add_artist(Rectangle((x/W,1-(y+h)/Hh),w/W,h/Hh,transform=f.transFigure,color=c,zorder=-1))
def box(x,y,w,h):return f.add_axes([x/W,1-(y+h)/Hh,w/W,h/Hh])
def para(x,y,w,s,size=9.55,lead=13.6,c=ink):
    p=FontProperties(size=size)
    line=''
    for word in s.split():
        tmp=(line+' '+word).strip()
        if TextToPath().get_text_width_height_descent(tmp,p,False)[0]>w:
            text(x,y,line,size,c=c);y+=lead;line=word
        else: line=tmp
    if line:text(x,y,line,size,c=c);y+=lead
    return y
def start(n,tag,title):
    global f
    f=plt.figure(figsize=(8.5,11),dpi=100)
    text(34,26,'DAER-SEM    /    MICROSCOPY HACKATHON 3     •     3.19',8.5,True,teal)
    text(578,26,tag,8.5,True,slate,'right');rect(34,43,544,1,teal)
    text(34,56,title,22,True)
    rect(34,751,544,.7,'#cfdbdf');text(34,760,'KNOW WHEN TO STOP     /     EXPLORATORY REPLAY     •     THREE SPECIMENS',8,True,slate)
    text(578,760,f'{n}   /   2',8.5,True,teal,'right')
def end(n):
    f.canvas.draw();rr=f.canvas.get_renderer()
    for t in f.texts:
        bb=t.get_window_extent(renderer=rr)
        if bb.x1*72/f.dpi>583 or bb.x0<0:print('CHECK WIDTH',t.get_text(),bb.x1*72/f.dpi)
    pdf.savefig(f);f.savefig('../proof'+str(n)+'.png',dpi=96);plt.close(f)
def table(y,columns,rows,inc=17):
    for j,row in enumerate(rows):
        yy=y+j*inc
        if j==0:rect(34,yy-3,544,inc,ink)
        elif row[0]=='Directional':rect(34,yy-3,544,inc,'#daf2ed')
        elif j%2==0:rect(34,yy-3,544,inc,'#f1f5f6')
        for i,v in enumerate(row):
            text(columns[i],yy,v,8.5,j==0 or row[0]=='Directional','white' if j==0 else ink,'left' if i==0 else 'right')
def section(y,label):text(34,y,label,12.7,True,teal)
data=read('stress').query("view=='bse_low'")
assert np.isclose(data.error.mean(),5.32919566)
with PdfPages('DAER_SEM_report.pdf',metadata={'Title':'DAER-SEM | When can a microscope stop?','Author':'DAER-SEM'}) as pdf:
    start(1,'MEASUREMENT & DECISION','When can a microscope stop?')
    print(para(34,91,540,'With one low-dwell backscattered-electron image per field, we reported 7 of 12 values with no observed error above 5 percentage points (pp). We tested whether a measurement survives a deliberate change of analysis scale. One valid result was withheld.',11,15))
    section(150,'One field, two readings')
    print(para(34,172,543,'We measured the projected eutectic-carbide area in 12 registered 1,024 × 1,024 HCCI crops [1]. Each fold held out one entire specimen. Using only the other two, we refit our frozen V4-0 logistic regression (LR) on relative intensity and local contrast. All 12 original masks reproduced exactly. The gate sees no labels or future views.'))
    print(para(34,234,258,'Average pixels in 2 × 2 blocks for the original mask. Bin again and repeat the same model at half the sampling density per axis. Lift the second mask back to the first grid. Keep the original area as the only estimate.',9.35,13.2))
    rect(34,314,257,56,'#e4f3f0')
    text(43,322,'Accept if max(gain, loss) ≤ 5 pp',11.3,True,teal)
    para(43,341,239,'Gain and loss are the fractions of the field switching into and out of the target.',8.65,11.4)
    print(para(34,381,258,'Otherwise abstain in the primary arm. A separate policy can request high dwell. The test probes scale sensitivity [2]. Its score has no calibrated probability interpretation.',9.35,13))
    ax=box(344,237,225,158);scatter(ax,data);ax.tick_params(labelsize=7.8);ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8);ax.xaxis.set_minor_locator(NullLocator())
    text(345,220,'12 held-out readings',10,True)
    text(345,432,'WC = water cooled     AC = air cooled',7.8,c=slate)
    section(459,'What changed at the same acquisition cost?')
    table(487,[41,238,314,378,432,498,570],[
      ['Method','All MAE','Reported','Correct','Wrong','Cov.','Acc. MAE'],
      ['Official training mean','14.259','12','0','12','100%','14.259'],
      ['V4-0, report all','5.329','12','8','4','100%','5.329'],
      ['Frozen v4.5','5.211','6','4','2','50.0%','3.184'],
      ['Old calls with V4-0 values','5.329','6','6','0','50.0%','1.261'],
      ['Directional','5.329','7','7','0','58.3%','1.526'],
      ['Net change control','5.329','8','8','0','66.7%','1.514']])
    print(para(34,610,543,'MAE in pp, averaged within specimen then across specimens. Acc. MAE uses accepted regions only. All six arms spent 5.033 million dwell-µs × crop pixels. Official fitted and Otsu low-only MAEs were 20.059 and 15.668 pp.',8.8,12,c=slate))
    print(para(34,659,543,'The primary met the prespecified test against v4.5. Replacing only the estimator removes both wrong stops on the original six calls. The gate adds one valid Overview report (AsCast Nital, 4.03 pp). At exactly two reports per specimen, both choices get six right, with MAE 1.538 versus 1.261 pp for the old calls with V4-0. A ranking advantage over the scale-only control remains unproven.',9.55,13.5))
    end(1)
    start(2,'FALSIFICATION & COST','What would overturn the result?')
    section(97,'Two scales can share the same error')
    a=preview('Q980_0h_WC_Overview_Nital')
    for j,(ix,t) in enumerate([(0,'BSE-L'),(1,'Reference  21.83%'),(2,'Original  40.92%'),(5,'FP orange  /  FN blue')]):
        ax=box(34+138*j,123,129,115)
        ax.imshow(a[ix],cmap='gray');ax.axis('off');text(98+138*j,243,t,8.4,True,ink,'center')
    print(para(34,262,544,'Water-cooled Overview Nital was rejected. Its 19.09 pp overestimate rose to 25.76 pp with high dwell. Across all low views, the two analysis scales shared 3.75% false-positive and 2.20% false-negative area on average. Their intersection-to-union interval contained the reference for only 4 of 7 accepted fields.',9.2,12.8))
    section(311,'Three attempts to break the decision rule')
    print(para(34,333,258,'1   Cancellation. The simpler |gain − loss| control accepted all eight valid measurements. The directional guard lost AsCast Overview Vilella (2.31 pp error) and removed no extra wrong stop. Its claimed advantage failed.',9.3,13))
    print(para(34,413,258,'2   Model agreement. Refits on individual training specimens and the pooled fit differed by ≤5 pp on six crops. Two air-cooled Overviews were still wrong by 10.30 and 13.50 pp. Adding this veto to the primary reduced seven correct reports to four.',9.3,13))
    print(para(316,333,262,'3   Extra dwell. We licensed a retry only if reciprocal training trials added a correct report without a new wrong report or damage. Three paid retries added none. Retrying all five rejections also added none. Always switching to high rescued zero and damaged one.',9.3,13))
    print(para(316,428,262,'That failure is estimator-specific. Official fitted thresholds rescued two fields at high dwell. Our fixed high-dwell LR improved IoU from 0.730 to 0.734 while its MAE rose to 5.492 pp.',9.3,13))
    section(503,'Where the evidence ends')
    print(para(34,526,544,'These 12 crops come from only three previously studied specimens. The four failing low readings are all Overviews from two heat-treated specimens. Reciprocal fits on single training specimens made 4 wrong calls among 12 directional acceptances across 24 repeated challenges. Neither that stress test nor the 0/7 outer wrong-stop count estimates a deployment guarantee.',9.45,13))
    print(para(34,586,544,'A post-score check on air-cooled Overview Vilella reduced the stress score from 44.27 to 0.29 pp when gray anchors were held and filter support approximately matched. The score reflects the processing pipeline. Validate the frozen rule on new, independently annotated specimens before relying on it.',9.45,13))
    rect(34,637,544,1,'#cfdbdf')
    print(para(34,648,544,'Data and methods   [1] Bachmann, Stiefel, Müller & Mücklich, HCCI v1, Zenodo 21931379 (2026), CC BY 4.0. Crops, overlays and binary masks derived here. [2] Lindeberg, Scale-space theory, J. Applied Statistics 21 (1994), 224–270. [3] Geifman & El-Yaniv, Selective Classification, NeurIPS 2017. See README for complete references.',8.1,11.2,c=slate))
    print(para(34,695,544,'We used the DL4EM starter for replay and scoring. The paired rebinning test and reporting-value checks are our implementation. Scale analysis and selective prediction [2, 3] are established ideas. No priority claim. Labels are approximate. Dwell cost excludes instrument overhead and does not measure dose.',8.1,11.2,c=slate))
    end(2)

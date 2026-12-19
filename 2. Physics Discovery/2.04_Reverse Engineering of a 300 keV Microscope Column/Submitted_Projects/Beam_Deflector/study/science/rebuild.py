"""Rebuild the published practice charts from aggregate tables only. No remote resources."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import os

for name in ("VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[name]="1"
os.environ["MPLBACKEND"]="Agg"

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
DATA=HERE/"data"
PAPER="#FBFAF7"
INK="#162F40"
SUB="#405A68"
MUTED="#516873"
TEAL="#006F69"
BLUE="#346C97"
ORANGE="#AE4826"
LINE="#CCD7D8"
PALE="#E7F1EE"
SAND="#F6EBE3"
STEEL="#738792"
FONT="DejaVu Sans"
MONO="DejaVu Sans Mono"
mpl.rcParams.update({"font.family":FONT,"axes.unicode_minus":True,"text.usetex":False,
    "svg.hashsalt":"microscope-geometry-study-v1","svg.fonttype":"path","axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.bottom":False,"axes.spines.left":False,
    "axes.facecolor":"none","xtick.color":MUTED,"ytick.color":MUTED})


def read(name):
    with (DATA/name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def lookup(rows, **fields):
    matches=[r for r in rows if all(r[key]==val for key,val in fields.items())]
    if len(matches)!=1:
        raise ValueError(f"Expected one row for {fields}, found {len(matches)}")
    return matches[0]


def field(rows, panel, method, name, condition="natural"):
    return float(lookup(rows,panel=panel,method=method,conditions=condition)[name])


def label(fig,x,y,s,size=13.5,weight="normal",color=INK,align="left",mono=False,**extra):
    return fig.text(x,y,s,ha=align,va="center",fontsize=size,color=color,weight=weight,
                    fontfamily=MONO if mono else FONT,**extra)


def rule(fig,y,x=.043,end=.958,color=LINE,weight=.8):
    fig.add_artist(Line2D([x,end],[y,y],color=color,linewidth=weight,transform=fig.transFigure,zorder=0))


def strip(fig,x,y,w,h,color):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=color,edgecolor="none",transform=fig.transFigure,zorder=-1))


def page(topic,title,subtitle,right):
    fig=Figure(figsize=(16,9),dpi=150,facecolor=PAPER)
    FigureCanvasAgg(fig)
    strip(fig,.043,.924,.006,.035,TEAL)
    label(fig,.060,.942,topic,11.5,"bold",TEAL)
    label(fig,.957,.942,right,11.5,"bold",MUTED,"right")
    label(fig,.043,.872,title,26.5,"bold")
    label(fig,.044,.814,subtitle,14.2,color=SUB)
    rule(fig,.774)
    return fig


def axis(fig,start,end,bottom,top,limits,ticks,labels=None,zero=False):
    ax=fig.add_axes([start,bottom,end-start,top-bottom],facecolor="none")
    ax.set_ylim(bottom,top); ax.set_xlim(*limits); ax.set_yticks([])
    ax.set_xticks(ticks,labels=labels if labels is not None else [str(t) for t in ticks])
    ax.tick_params(axis="x",length=0,pad=7,labelsize=11.7)
    for tick in ticks:
        ax.axvline(tick,color=STEEL if zero and tick==0 else LINE,lw=1.1 if zero and tick==0 else .65,zorder=0)
    return ax


def interval(ax,y,mean,lo,hi,color,marker="o"):
    ax.plot([lo,hi],[y,y],color=color,lw=2.25,solid_capstyle="round",zorder=2)
    ax.plot([lo,hi],[y,y],linestyle="none",color=color,marker="|",ms=8,markeredgewidth=1.35,zorder=3)
    ax.plot(mean,y,marker=marker,ms=7.5,markerfacecolor=color,markeredgewidth=.8,
            markeredgecolor=PAPER,lw=0,zorder=4)


def score_comparison():
    rows=read("contrasts.csv")
    fig=page("LEVEL 3    /    PAIRED SCORE DIFFERENCES",
             "A displacement fit captures much of the score gain",
             "Full correction minus each alternative on the 52-property score. Each pair uses the same 102 simulated images.",
             "PRACTICE PANELS    •    51 ACQUISITION UNITS")
    label(fig,.043,.735,"COLUMNS",10.8,"bold",MUTED)
    label(fig,.147,.735,"COMPARATOR",10.8,"bold",MUTED)
    label(fig,.497,.735,"SCORE GAIN × 1,000",10.8,"bold",MUTED,"center")
    label(fig,.738,.735,"GAIN × 1,000   [95% INTERVAL]",10.8,"bold",MUTED,"center")
    label(fig,.955,.735,"WINS",10.8,"bold",MUTED,"right")
    ax=axis(fig,.353,.643,.193,.703,(-.85,13.15),[0,3,6,9,12],zero=True)
    items=[
        ("first32","natural","original",.677,"Original solver",BLUE),
        ("first32","natural","physics",.622,"Physical fit",BLUE),
        ("first32","natural","static",.567,"Fixed offset",BLUE),
        ("first32","natural","distance",.512,"Displacement fit",TEAL),
        ("first32","natural","learned_no_current",.457,"No added current term",TEAL),
        ("support16","natural","distance",.374,"Displacement fit",TEAL),
        ("support16","masked","distance",.314,"Same fit, views masked",ORANGE),
        ("joint40","natural","original",.228,"Original solver",BLUE)]
    for y,n in [(.677,32),(.374,16),(.228,40)]:
        label(fig,.044,y,str(n),15.5,"bold")
    rule(fig,.415); rule(fig,.270)
    for panel,condition,control,y,text,color in items:
        a=lookup(rows,panel=panel,conditions=condition,method="learned",control=control,metric="score")
        delta,lo,hi=[1000*float(a[j]) for j in ("gain","low","high")]
        label(fig,.147,y,text,12.4,weight="bold" if condition=="masked" else "normal",
              color=ORANGE if condition=="masked" else INK)
        interval(ax,y,delta,lo,hi,color,"D" if condition=="masked" else "o")
        label(fig,.660,y,f"{delta:6.3f}  [{lo:6.3f}, {hi:6.3f}]".replace("-","−"),11.3,"normal",INK,mono=True)
        label(fig,.955,y,f"{a['wins']}/{a['n']}",12.5,"bold",color,"right")
    rule(fig,.118)
    label(fig,.043,.081,"Intervals resample whole instruments. Six masks per instrument in the 16-column stress check share the same observations.",
          12.0,color=SUB)
    label(fig,.043,.041,"The 40-column comparison has no displacement control. The 32-column comparison retains one identifier used at a lower level.",
          12.0,color=SUB)
    return fig


def precision():
    rows=read("precision.csv")
    fig=page("LEVEL 3    /    UNCERTAINTY",
             "Do the intervals cover all 52 properties at once?",
             "A column counts as covered only when all 52 true values fall inside their own intervals.",
             "SIMULATION    •    40 TEST + 39 CALIBRATION COLUMNS")
    label(fig,.043,.732,"INTERVAL RULE",10.8,"bold",MUTED)
    label(fig,.456,.732,"WHOLE-COLUMN COVERAGE",10.8,"bold",MUTED,"center")
    label(fig,.812,.732,"MEAN HALF-WIDTH   /   PRIOR SD",10.8,"bold",MUTED,"center")
    a=axis(fig,.329,.584,.287,.645,(0,1),[0,.25,.5,.75,1],["0","25%","50%","75%","100%"])
    b=axis(fig,.703,.943,.287,.645,(0,.330),[0,.10,.20,.30],["0","0.10","0.20","0.30"],zero=True)
    label(fig,.043,.666,"REPORTED MARGINAL INTERVALS",10.4,"bold",BLUE)
    label(fig,.043,.463,"SEPARATE JOINT CALIBRATION",10.4,"bold",TEAL)
    rule(fig,.496)
    specs=[("original","local","raw2","Original  ±2 SD",.608,STEEL),
           ("corrected","local","raw2","Corrected  ±2 SD",.541,BLUE),
           ("corrected","old_adaptive","r36","Earlier width model",.397,TEAL),
           ("corrected","adaptive","r36","Revised width model",.327,ORANGE)]
    chosen=[]
    for center,rule_name,rank,title,y,color in specs:
        d=lookup(rows,center=center,family="all",rule=rule_name,rank=rank)
        hits=int(d["hits"]); width=float(d["mean"])
        label(fig,.043,y,title,14.1,"bold" if rank=="r36" else "normal")
        interval(a,y,hits/40,float(d["lower"]),float(d["upper"]),color,"s" if rank=="r36" else "o")
        label(fig,.652,y,f"{hits}/40",13.4,"bold",color,"right")
        b.barh(y,width,height=.028,align="center",color=color,zorder=3)
        b.text(width+.008,y,f"{width:.3f}",ha="left",va="center",fontsize=12.7,
               color=INK,fontfamily=MONO,weight="bold")
        chosen.append(d)
    earlier,revised=chosen[-2:]
    penalty=100*(float(revised["mean"])/float(earlier["mean"])-1)
    strip(fig,.043,.135,.914,.072,PALE)
    label(fig,.058,.171,f"The revised model was {penalty:.1f}% wider at the same {earlier['hits']}/40 coverage.",
          15.6,"bold",TEAL)
    label(fig,.043,.090,"Whiskers are exact 95% binomial intervals. The two joint rules use the same corrected estimates and the 36th of 39 calibration scores.",
          11.8,color=SUB)
    label(fig,.043,.047,"The competition scores point errors and marginal intervals. Joint coverage is a separate calibration check.",
          11.8,color=SUB)
    return fig


def height():
    rows=read("comparisons.csv"); pairs=read("contrasts.csv"); report=read("reported.csv")
    def count(key):
        return int(lookup(report,panel="joint40",key=key)["value"])
    def point(method):
        return field(rows,"joint40",method,"height_mae_mm")
    orig,full=point("original"),point("learned")
    z=lookup(pairs,panel="joint40",control="original",metric="height_mae_mm")
    fig=page("LEVEL 3    /    GUN DEFLECTOR POSITION",
             f"Mean absolute axial error fell from {orig:.3f} to {full:.3f} mm",
             "The 40-column result compares the full camera correction with the original solver. Smaller errors are better.",
             "SIMULATED COLUMNS    •    FIXED 102-IMAGE SCHEDULE")
    label(fig,.043,.731,"PANEL",10.8,"bold",MUTED)
    label(fig,.145,.731,"ESTIMATOR",10.8,"bold",MUTED)
    label(fig,.499,.731,"MEAN ABSOLUTE ERROR   /   mm",10.8,"bold",MUTED,"center")
    ax=axis(fig,.320,.683,.199,.696,(0,2.20),[0,.5,1.,1.5,2.],["0","0.5","1.0","1.5","2.0"],zero=True)
    for y in (.512,.318):
        rule(fig,y,.043,.689)
    specs=[
        ("first32","original",.666),("first32","distance",.608),("first32","learned",.550),
        ("support16","original",.471),("support16","distance",.413),("support16","learned",.355),
        ("joint40","original",.271),("joint40","learned",.213)]
    names={"original":"Original","distance":"Displacement","learned":"Full correction"}
    colors={"original":STEEL,"distance":BLUE,"learned":TEAL}
    for panel,method,y in specs:
        a=lookup(rows,panel=panel,method=method,conditions="natural")
        if method=="original":
            label(fig,.043,y,f"n = {a['n']}",13.7,"bold")
        v=float(a["height_mae_mm"])
        label(fig,.145,y,names[method],12.8,"bold" if method=="learned" else "normal",TEAL if method=="learned" else INK)
        ax.barh(y,v,height=.029,color=colors[method],zorder=3)
        ax.text(v+.036,y,f"{v:.3f}",ha="left",va="center",fontsize=12.2,
                weight="bold" if method=="learned" else "normal",fontfamily=MONO,color=INK)
    strip(fig,.716,.190,.240,.544,PALE)
    label(fig,.737,.684,"40-COLUMN COMPARISON",10.8,"bold",TEAL)
    label(fig,.737,.608,f"{float(z['gain']):.3f} mm",24.8,"bold",TEAL)
    label(fig,.737,.552,"Mean reduction in error",13.5,"bold")
    label(fig,.737,.509,f"95% interval  {float(z['low']):.3f}–{float(z['high']):.3f} mm",12.1,color=SUB)
    rule(fig,.459,.737,.935,"#ADCAC7")
    label(fig,.737,.397,f"{count('correction_fallbacks')} fallbacks",16.4,"bold")
    label(fig,.737,.354,"Original estimate retained",12.4,color=SUB)
    label(fig,.737,.284,f"{count('over_five_mm_nonfallback')} errors above 5 mm",15.3,"bold",ORANGE)
    label(fig,.737,.241,"Both after a completed fit",12.4,color=SUB)
    rule(fig,.119)
    label(fig,.043,.080,"The 95% interval uses paired resampling of whole columns. Only the first two panels tested a displacement fit.",12.0,color=SUB)
    label(fig,.043,.041,"Axial position is measured from the source. These results concern a simulated component location, with no measured steering benefit.",12.0,color=SUB)
    return fig


def paired63():
    rows=read("effects63.csv")
    base=lookup(rows,method="distance"); fit=lookup(rows,method="full")
    fig=page("LEVEL 3    /    GUN DEFLECTOR POSITION",
             f"Mean absolute axial error fell from {float(base['height_mae_mm']):.3f} to {float(fit['height_mae_mm']):.3f} mm",
             "The full fit adds spot radius to displacement and calibrates its uncertainty. All eight methods share the same 102 images per column.",
             "63 SIMULATED COLUMNS    •    51 UNITS EACH")
    label(fig,.043,.732,"METHOD",10.8,"bold",MUTED)
    label(fig,.424,.732,"MEAN ABSOLUTE ERROR   /   mm",10.8,"bold",MUTED,"center")
    label(fig,.729,.732,"ERROR SAVED BY FULL FIT   /   mm",10.8,"bold",MUTED,"center")
    label(fig,.953,.732,"PRACTICE SCORE",10.8,"bold",MUTED,"right")
    ax=axis(fig,.290,.597,.193,.704,(0,2.26),[0,.5,1.,1.5,2.],["0","0.5","1.0","1.5","2.0"],zero=True)
    specs=[
        ("original","Original solver",.672,STEEL),
        ("physics","Physical fit, scale 4",.615,STEEL),
        ("physical_match","Physical fit, scale 0.5",.558,STEEL),
        ("static","Fixed offset, scale 1",.501,STEEL),
        ("static_match","Fixed offset, scale 0.5",.444,STEEL),
        ("distance","Displacement fit",.364,BLUE),
        ("no_current","No added current term",.307,BLUE),
        ("full","Full correction",.225,TEAL)]
    rule(fig,.404);strip(fig,.043,.192,.914,.067,PALE)
    for method,title,y,color in specs:
        d=lookup(rows,method=method)
        main=method in ("distance","full")
        weight="bold" if main else "normal"
        label(fig,.050,y,title,13.1,weight,color if main else INK)
        v=float(d["height_mae_mm"])
        ax.barh(y,v,height=.028,color=color,zorder=3)
        ax.text(v+.041,y,f"{v:.3f}",ha="left",va="center",fontsize=12.3,
                weight=weight,fontfamily=MONO,color=INK)
        if method!="full":
            val,lo,hi=[float(d[j]) for j in ("height_saved_mm","height_low_mm","height_high_mm")]
            string=f"{val:.3f}  [{lo:6.3f}, {hi:.3f}]".replace("-","−")
            label(fig,.727,y,string,11.8,weight,ORANGE if lo<=0 else INK,"center",True)
        else:
            label(fig,.727,y,"Reference",12.5,"bold",TEAL,"center")
        label(fig,.950,y,f"{float(d['score']):.6f}",12.3,weight,color if main else INK,"right",True)
    rule(fig,.117)
    label(fig,.043,.080,
          f"Score gain over displacement  +{float(base['score_gain']):.6f}  [{float(base['score_low']):.6f}, {float(base['score_high']):.6f}].  The extra current term alone had no clear benefit.",
          12.0,color=SUB)
    label(fig,.043,.042,
          "Brackets use paired 95% bootstrap intervals. One new false claim and an uncertain lead over the closest rival failed our stricter comparison.",
          12.0,color=SUB)
    return fig


def reliability63():
    rows=read("reliability63.csv")
    event=lookup(read("effects63.csv"),method="distance")
    def statistic(name):
        return lookup(rows,method="full",measure=name)
    p=statistic("properties_covered"); q=statistic("columns_covered")
    fig=page("LEVEL 3    /    REPORTING RELIABILITY",
             f"{float(p['rate']):.1%} covered by property, {float(q['rate']):.1%} by microscope",
             "The full correction reports 52 estimates per instrument. One missed interval is enough to lose complete coverage.",
             "63 SIMULATED COLUMNS    •    FULL CORRECTION")
    label(fig,.043,.732,"WHAT IS COUNTED?",10.8,"bold",MUTED)
    label(fig,.540,.732,"OBSERVED FRACTION",10.8,"bold",MUTED,"center")
    label(fig,.841,.732,"COUNT",10.8,"bold",MUTED,"right")
    label(fig,.952,.732,"RATE",10.8,"bold",MUTED,"right")
    ax=axis(fig,.349,.733,.280,.649,(0,1),[0,.25,.50,.75,1],["0","25%","50%","75%","100%"],zero=True)
    label(fig,.043,.668,"REPORTED ±2 SD INTERVALS",10.7,"bold",TEAL)
    label(fig,.043,.460,"FALSE PRECISION CLAIMS",10.7,"bold",ORANGE)
    rule(fig,.497)
    tests=[("properties_covered","Properties inside their intervals",.608,TEAL),
           ("columns_covered","Columns with all 52 inside",.535,TEAL),
           ("false_tight_per_claim","Wrong among tight claims",.391,ORANGE),
           ("false_tight_per_column","Columns with ≥1 wrong claim",.318,ORANGE)]
    for key,title,y,color in tests:
        r=statistic(key)
        h,n=int(r["count"]),int(r["denominator"])
        label(fig,.043,y,title,13.2,"normal")
        ax.barh(y,1,height=.031,color="#E5EAEA",zorder=1)
        ax.barh(y,h/n,height=.031,color=color,zorder=3)
        label(fig,.843,y,f"{h:,}/{n:,}",12.6,"normal",INK,"right",True)
        label(fig,.951,y,f"{h/n:.1%}",14.3,"bold",color,"right")
    strip(fig,.043,.133,.914,.073,SAND)
    label(fig,.057,.170,
          f"Compared with displacement, {event['removed_false_tight']} false claims disappeared and {event['new_false_tight']} new one appeared.",
          15.6,"bold",ORANGE)
    label(fig,.043,.088,"A tight claim has a two-SD half-width at most 0.10 of the prior SD. A false claim exceeds that fixed error tolerance.",12.1,color=SUB)
    label(fig,.043,.045,"The 3,276 properties share 63 columns. These percentages describe one practice panel and do not certify a future instrument.",12.1,color=SUB)
    return fig


def optical_path():
    """A fully labelled analytic illustration, not the full simulator or a camera frame."""
    from matplotlib.patches import Circle
    case=read("schematic.csv")
    fig=page("OPTICAL PRINCIPLE    /    MODEL ILLUSTRATION",
             "Different axial positions can give the same detector hit",
             "At a fixed drive, a different gain can offset a change in axial position. The full correction uses two camera features.",
             "SCHEMATIC    •    NO MEASURED DATA")
    rule(fig,.133)
    label(fig,.044,.722,"01   A POSITION–GAIN AMBIGUITY",12.1,"bold",INK)
    label(fig,.535,.722,"02   WHAT THE CAMERA REPORTS",12.1,"bold",INK)
    left=fig.add_axes([.053,.370,.418,.309])
    left.set_xlim(-.045,1.12);left.set_ylim(-.034,.084);left.axis("off")
    left.plot([0,1],[0,0],dashes=[4,3],color=STEEL,lw=1.1)
    left.plot([1,1],[-.004,.079],lw=4,color=STEEL,solid_capstyle="butt")
    left.plot([0,.20],[0,0],color=INK,lw=2.7)
    hits=[]
    for row,color in zip(case,(BLUE,ORANGE)):
        x=float(row["bend_z"]);L=float(row["detector_z"]);m=float(row["slope"])
        hit=(L-x)*m
        hits.append(hit)
        left.plot([x,x],[-.007,.017],lw=7,color=color,alpha=.23)
        left.plot([x,L],[0,hit],color=color,lw=2.5,zorder=2)
        left.scatter([x],[0],s=48,zorder=4,edgecolor=PAPER,facecolor=color,lw=1)
        left.text(x,-.011,f"{row['path']}   z = {x:.2f}",color=color,fontsize=12.4,
                  ha="center",va="top",weight="bold")
    if abs(hits[0]-hits[1])>1e-12:
        raise ValueError("Illustrative endpoints disagree")
    left.plot([.20,.50],[0,0],color=ORANGE,lw=2.5,zorder=1)
    left.scatter([0],[0],color=INK,s=35,marker=">",zorder=5)
    left.scatter([1],[hits[0]],s=95,facecolor=TEAL,edgecolor=PAPER,lw=1.2,zorder=5)
    left.text(0,.010,"Incident ray",fontsize=11.6,color=SUB,ha="left")
    left.text(.945,.071,"Same hit",ha="right",fontsize=12.6,color=TEAL,weight="bold")
    left.text(1,-.011,"Detector",va="top",ha="center",color=SUB,fontsize=12.0)
    left.text(1,-.025,"L = 1.00",va="top",ha="center",color=SUB,fontsize=11.3)
    label(fig,.044,.340,"Hit position  =  slope × (L − z)",14.4,"bold",INK)
    for k,(row,color) in enumerate(zip(case,(BLUE,ORANGE))):
        x=float(row["bend_z"]);m=float(row["slope"])
        label(fig,.045,.277-.061*k,
              f"{row['path']}    {m:.3f} × (1 − {x:.2f}) = {hits[k]:.3f}",13.9,"bold",color,mono=True)
    fig.add_artist(Line2D([.505,.505],[.184,.728],lw=.8,color=LINE,transform=fig.transFigure))
    cam=fig.add_axes([.530,.357,.229,.316])
    cam.set_aspect("equal");cam.set_xlim(-1,1);cam.set_ylim(-1,1)
    cam.set_facecolor("#F0F2EF");cam.set_xticks([]);cam.set_yticks([])
    for border in cam.spines.values():
        border.set_visible(True);border.set_color(LINE)
    cam.plot([-.88,.88],[0,0],dashes=[3,3],lw=.8,color=STEEL)
    cam.plot([0,0],[-.88,.88],dashes=[3,3],lw=.8,color=STEEL)
    center=(.45,.35);rad=.312
    for r in range(20,0,-1):
        cam.add_patch(Circle(center,.022*r,edgecolor="none",facecolor=TEAL,alpha=.045))
    cam.add_patch(Circle(center,rad,facecolor="none",edgecolor=TEAL,lw=1.6,linestyle=(0,(4,2))))
    cam.scatter([0],[0],marker="+",s=95,color=INK,zorder=6)
    cam.plot([0,center[0]],[0,center[1]],color=BLUE,lw=2.6)
    cam.plot([center[0],center[0]],[center[1],center[1]+rad],color=TEAL,lw=2.6)
    cam.scatter(*center,s=32,facecolor=INK,edgecolor=PAPER,lw=.9,zorder=6)
    cam.text(-.06,-.09,"Origin",fontsize=11.4,color=SUB,ha="right",va="top")
    cam.text(.235,.016,"r",fontsize=14.5,color=BLUE,weight="bold",ha="center",va="top")
    cam.text(.55,.464,"R",fontsize=13.4,color=TEAL,weight="bold",ha="left",va="center")
    cam.text(-.86,-.824,"Illustrative camera plane",color=MUTED,fontsize=9.9)
    label(fig,.754,.611,"r   Spot displacement",13.2,"bold",BLUE)
    label(fig,.754,.565,"Distance from origin",12.1,color=SUB)
    label(fig,.754,.520,"to the centroid",12.1,color=SUB)
    label(fig,.754,.450,"R   RMS spot radius",13.2,"bold",TEAL)
    label(fig,.754,.405,"Spread about the centroid",12.1,color=SUB)
    label(fig,.535,.304,"One fitted correction per deflected view",13.7,"bold",INK)
    label(fig,.535,.243,"Bias  =  a + b × r / (20 mm) + c × R / (1 mm)",13.4,color=TEAL)
    label(fig,.043,.089,"The free-space example uses normalized lengths and an exaggerated vertical scale. It illustrates why displacement can be ambiguous.",11.9,color=SUB)
    label(fig,.043,.046,"The calibration learns a radial discrepancy in four views. The physical fit then estimates the gun deflector’s position, gain and rotation.",11.9,color=SUB)
    return fig


CHARTS={"optical_path":optical_path,"score_comparison":score_comparison,"precision":precision,"height":height,"paired63":paired63,"reliability63":reliability63}


def save(name,fig,folder):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for artist in fig.texts:
        box=artist.get_window_extent(renderer)
        if box.xmin<0 or box.ymin<0 or box.xmax>fig.bbox.xmax or box.ymax>fig.bbox.ymax:
            raise ValueError(f"Text outside figure in {name}: {artist.get_text()}")
    with (folder/(name+".png")).open("xb") as target:
        fig.savefig(target,format="png",dpi=150,metadata={"Software":"Matplotlib"})
    with (folder/(name+".svg")).open("xb") as target:
        fig.savefig(target,format="svg",metadata={"Date":None,"Creator":"Matplotlib"})
    fig.clear()
    print(f"Built {name} (PNG and SVG)")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,metavar="NEW_DIR",
                        help="Create a new figure directory under an existing parent. Existing paths are refused.")
    parser.add_argument("--only",choices=sorted(CHARTS),help="Rebuild just one chart")
    args=parser.parse_args()
    try:
        args.output.mkdir(exist_ok=False)
    except OSError:
        parser.error("Choose a new output directory under an existing writable parent.")
    names=[args.only] if args.only else list(CHARTS)
    for name in names:
        save(name,CHARTS[name](),args.output)


if __name__=="__main__":
    main()

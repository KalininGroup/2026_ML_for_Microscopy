import json
from reportlab.lib.pagesizes import A4
from reportlab.platypus import *
from reportlab.lib.styles import ParagraphStyle as PS
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
R=json.load(open("results/results.json")); T,S=R["test"],R["shifted"]
navy,teal,orange,light=[colors.HexColor(x) for x in ("#0B1F33","#0F9D9A","#F28C28","#F2F6F8")]
W,H=A4; M=36; CW=W-2*M
body=PS("b",fontName="Helvetica",fontSize=9.2,leading=12.6,textColor=navy,spaceAfter=4)
h=PS("h",parent=body,fontName="Helvetica-Bold",fontSize=12,leading=15,textColor=teal,spaceBefore=5)
small=PS("s",parent=body,fontSize=7.6,leading=10,textColor=colors.HexColor("#566573"))
big=PS("n",parent=body,fontName="Helvetica-Bold",fontSize=21,leading=24,alignment=1,textColor=teal)
lab=PS("l",parent=small,alignment=1)
def P(t,s=body): return Paragraph(t,s)
def img(p,w=CW):
    a,b=ImageReader(p).getSize(); return Image(p,w,w*b/a)
def first(c,d):
    c.setFillColor(navy); c.rect(0,H-112,W,112,fill=1,stroke=0); c.setFillColor(orange); c.rect(0,H-116,W,4,fill=1,stroke=0)
    c.setFillColor(colors.white); c.setFont("Helvetica-Bold",30); c.drawString(M,H-46,"TrustField")
    c.setFont("Helvetica",13); c.drawString(M,H-67,"Know when to trust an electron-holography phase map")
    c.setFont("Helvetica-Bold",11); c.drawString(M,H-93,"Hammam Abu Saleh")
    c.setFont("Helvetica",8.5); c.drawRightString(W-M,H-93,"Microscopy Hackathon 3  |  Challenge 3.20: Trust the field")
def later(c,d):
    c.setFillColor(navy); c.rect(0,H-24,W,24,fill=1,stroke=0); c.setFillColor(colors.white); c.setFont("Helvetica-Bold",9)
    c.drawString(M,H-16,"TrustField"); c.drawRightString(W-M,H-16,"Hammam Abu Saleh")
def table(rows,widths,hi=1):
    t=Table(rows,colWidths=widths)
    t.setStyle(TableStyle([("FONT",(0,0),(-1,-1),"Helvetica",8.2),("FONT",(0,0),(-1,0),"Helvetica-Bold",8.2),
      ("BACKGROUND",(0,0),(-1,0),navy),("TEXTCOLOR",(0,0),(-1,0),colors.white),("BACKGROUND",(0,hi),(-1,hi),colors.HexColor("#FDEBD3")),
      ("ALIGN",(1,0),(-1,-1),"CENTER"),("LINEBELOW",(0,1),(-1,-1),.4,colors.HexColor("#D5DDE3")),("TOPPADDING",(0,0),(-1,-1),2.5),("BOTTOMPADDING",(0,0),(-1,-1),2.5)]))
    return t
a,g=T["adaptive"],T["gated16"]
cards=Table([[P(f"{g['frames']/a['frames']:.1f}x",big),P(f"{a['coverage']:.0%}",big),P(f"{a['wrong']:.1%}",big)],
 [P("fewer frames than the gated 16-pair baseline",lab),P(f"of scenes accepted (baseline {g['coverage']:.0%})",lab),P(f"confidently wrong (baseline {g['wrong']:.1%}; ungated {T['fixed16']['wrong']:.0%})",lab)]],colWidths=[CW/3]*3)
cards.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),light),("LINEAFTER",(0,0),(1,-1),3,colors.white),("VALIGN",(0,0),(-1,-1),"TOP")]))
def row(name,d): return [name,f"{d['frames']:.1f}",f"{d['coverage']:.1%}",f"{d['wrong']:.1%}",f"{d['rmse']:.3f}",f"{d['grad']:.3f}"]
rows=[["Method (600 unseen scenes)","Frames","Accepted","Conf. wrong","Phase RMSE*","Grad. RMSE*"],row("TrustField (adaptive)",a)]
rows+=[row(f"Fixed {n} pairs + same gate",T[f"gated{n}"]) for n in (4,8,16)]+[row(f"Fixed {n} pairs, no gate",T[f"fixed{n}"]) for n in (4,16)]
names=dict(nominal="Nominal",low_dose="Low dose",low_visibility="Low fringe visibility",phase_jump="Phase jump (charging)",stale_reference="Stale reference")
fr=[["Condition (test)","Scenes","Accepted","Conf. wrong (within condition)"]]+[[names[f],str(v["count"]),f"{v['coverage']:.0%}",f"{v['wrong']:.0%}"] for f,v in T["by_fault"].items()]
cov=[T["interval"][n]["coverage"] for n in T["interval"]]+[S["interval"][n]["coverage"] for n in S["interval"]]
story=[Spacer(1,80),P("<b>Problem.</b> A smooth phase map can hide a bad measurement. Noise, drift, weak fringes and reference errors all produce plausible images. TrustField reconstructs the phase, states how uncertain each pixel is, and decides whether to <b>accept</b>, <b>acquire more</b> or <b>flag</b>."),
 cards,P("Approach",h),
 P("<b>1. Reconstruct.</b> Fourier sideband filtering with one fixed aperture, so every method has the same spatial resolution. Fringe drift is removed per frame before coherent complex averaging."),
 P("<b>2. Quantify.</b> Shot noise is measured in empty Fourier space and propagated to a per-pixel phase sigma. Quantiles learned on 300 calibration scenes turn it into 90% intervals."),
 P("<b>3. Decide.</b> Starting at 2 pairs and doubling to 16: flag if frames disagree more than noise allows (drift, charging); accept if the calibrated scene error bound is at most 0.12 rad; flag early if even 16 pairs cannot reach it. Only observable quantities are used."),
 img("results/fig_examples.png",CW*.96),P("Three synthetic scenes. Columns: first hologram, known truth, reconstruction with decision, 90% interval half-width.",small),
 PageBreak(),P("Results on held-out scenes",h),table(rows,[CW*.34]+[CW*.132]*5),
 P("Frames count object and reference. *Errors are over accepted scenes only, so method rows cover different scene subsets. Gradient error is in rad per pixel.",small),
 img("results/fig_metrics.png"),
 P(f"<b>Calibration.</b> Pixel coverage of the nominal 90% interval stays between {min(cov):.0%} and {max(cov):.0%} across all frame counts, on both the test and shifted sets."),
 P(f"<b>Domain shift</b> (smaller, more numerous objects and 30% lower dose): TrustField accepts {S['adaptive']['coverage']:.0%} with {S['adaptive']['wrong']:.1%} confidently wrong at {S['adaptive']['frames']:.1f} frames, against {S['gated16']['coverage']:.0%}, {S['gated16']['wrong']:.1%} and 32 frames for the gated baseline."),
 P("Where it works, and where it fails",h),table(fr,[CW*.34,CW*.14,CW*.18,CW*.34],hi=5),
 P("<b>Failure found:</b> every confidently wrong decision comes from a stale reference. It is consistent from frame to frame, so scatter-based checks cannot see it. The practical remedy to test next is an independent verification reference, counted in the frame budget."),
 P("<b>Caveats.</b> All results are synthetic; experimental data were not evaluated. Part of the coverage gain over the 16-pair baseline on charging scenes comes from stopping before the jump occurs, so the result describes the specimen state at acquisition time. The 0.12 rad tolerance is a design choice. Phase gradients are not interpreted as magnetic fields."),
 P("Reproducibility: fixed seeds, CPU only; <font name='Courier'>python study.py</font> regenerates the numbers and figures. AI assistance: code and text were drafted with Claude (Anthropic).",small)]
SimpleDocTemplate("TrustField_Summary.pdf",pagesize=A4,leftMargin=M,rightMargin=M,topMargin=36,bottomMargin=28,title="TrustField",author="Hammam Abu Saleh").build(story,onFirstPage=first,onLaterPages=later)

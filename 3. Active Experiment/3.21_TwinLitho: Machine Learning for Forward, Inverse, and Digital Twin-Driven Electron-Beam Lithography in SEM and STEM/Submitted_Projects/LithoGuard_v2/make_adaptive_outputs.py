from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

ROOT=Path(__file__).parent; R=ROOT/'results'; OUT=ROOT/'outputs_v1'; OUT.mkdir(exist_ok=True)  # v1.1 fix: was ROOT.parent (outside the project)
s=json.loads((R/'adaptive_summary.json').read_text()); p=json.loads((R/'calibration_parameters.json').read_text())
s0=json.loads((R/'summary.json').read_text())
lookup={(r['condition'],r['method']):r['IoU'] for r in s}
conds=list(dict.fromkeys(r['condition'] for r in s)); methods=list(dict.fromkeys(r['method'] for r in s))
base,nom,rob,phys,adapt=methods
mean=lambda m:np.mean([lookup[c,m] for c in conds])
ex=np.load(R/'adaptive_example.npz')
teal='#087b75'; ink='#233545'; grey='#8b9bab'; orange='#d38541'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(9,3.2),layout='constrained')
x=np.arange(4);w=.16
for i,(m,colour) in enumerate(zip(methods,[grey,'#9fb7c9','#7466b2',orange,teal])):
    vals=[lookup[c,m] for c in conds]
    ax.bar(x+(i-2)*w,vals,w,label=m,color=colour)
    if m==adapt:
        for j,v in enumerate(vals):ax.text(x[j]+2*w,v+.018,f'{v:.2f}',fontsize=9,ha='center',weight='bold',color=teal)
ax.set(xticks=x,xticklabels=['Official shift','Opposite drift','Gain loss + blur','Mismatched halo'],ylim=(0,1.13),ylabel='Mean IoU');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
ax.legend(loc='upper center',bbox_to_anchor=(.48,-.17),ncol=3,fontsize=8,frameon=False)
fig.savefig(R/'adaptive_scores.png',dpi=180);plt.close(fig)
def panels(name,items):
    fig,axes=plt.subplots(1,len(items),figsize=(10,2.5),layout='constrained')
    for ax,(key,title,cmap) in zip(axes,items):
        limits={'vmin':0,'vmax':1} if key=='risk' else ({'vmin':0,'vmax':4} if key in ('observed','fit','coupon','dose') else {'vmin':0,'vmax':1})
        ax.imshow(ex[key],origin='lower',cmap=cmap,interpolation='nearest',**limits)
        ax.set_title(title,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
    fig.savefig(R/name,dpi=180);plt.close(fig)
panels('calibration_example.png',[('coupon','Diagnostic dose','magma'),('observed','Noisy observation','magma'),('fit','Fitted exposure','magma')])
panels('adaptive_patterns.png',[('target','Target','gray'),('baseline','Physics','gray'),('open_loop','Robust, no feedback','gray'),('adaptive','Adaptive','gray'),('risk','Scenario agreement','viridis')])
# paper-style report
c=canvas.Canvas(str(OUT/'LithoGuard_Research_Summary.pdf'),pagesize=A4)
W,H=A4;L=42;C=W-2*L
def text(txt,y,size=10.3,lead=14.3,bold=False):
    st=ParagraphStyle('body',fontName='Helvetica-Bold' if bold else 'Helvetica',fontSize=size,leading=lead,textColor=colors.HexColor(ink))
    para=Paragraph(txt,st);_,h=para.wrap(C,1000);para.drawOn(c,L,y-h);return y-h
def sec(title,y):
    c.setFont('Helvetica-Bold',12);c.setFillColor(colors.HexColor(teal));c.drawString(L,y,title);return y-9
def image(name,y,h):
    c.drawImage(str(R/name),L,y-h,C,h,preserveAspectRatio=True,anchor='c');return y-h-5
def footer(page):
    c.setStrokeColor(colors.HexColor('#ccd8da'));c.line(L,36,W-L,36)
    c.setFillColor(colors.HexColor('#61717b'));c.setFont('Helvetica',8);c.drawString(L,24,'Microscopy Hackathon 3 | Challenge 3.21 | December 2026');c.drawRightString(W-L,24,str(page))
def title(main,sub):
    c.setFillColor(colors.HexColor(teal));c.rect(L,H-47,34,4,stroke=0,fill=1)
    c.setFillColor(colors.HexColor(ink));c.setFont('Times-Bold',24);c.drawString(L,H-77,main)
    c.setFont('Helvetica',11);c.drawString(L,H-98,sub)
    return H-119
y=title('LithoGuard: calibrate, then fabricate','Adaptive inverse electron-beam lithography in a digital twin')
y=text('<b>Motivation.</b> A dose plan can work in a nominal simulator but fail when the electron beam drifts or scattering changes. We address this by treating calibration and inverse design as a single feedback loop, rather than making a fixed dose plan more aggressive.',y)-18
y=sec('Approach',y)
y=text('First, a separate asymmetric diagnostic pattern is exposed in the synthetic twin. A noisy continuous exposure image is used to estimate horizontal and vertical drift, gain and core scattering width. Integer translation is found by registration; gain is fitted by least squares and core width by a bounded scalar search. The target layout and true process parameters are not used during calibration.',y)-8
y=text('Second, a class-balanced margin loss penalizes exposure on the wrong side of the development threshold (1). Bounded L-BFGS-B uses the adjoint of the fitted simulator. Dose is limited to the normalized interval [0, 4]. For inspection, a five-scenario disagreement map highlights pixels whose development changes under small perturbations.',y)-13
y=image('calibration_example.png',y,126)
y=text('Figure 1. Known calibration dose, noisy synthetic measurement, and exposure predicted by the fitted twin. The calibration pattern is not one of the evaluation layouts.',y,8.5,11)-15
y=sec('Experimental design',y)
y=text('The original TwinLitho benchmark uses 80 x 80 layouts at 0.5 nm pitch. We first reproduce its nominal and shifted evaluations (12 held-out layouts and 8 unseen bowties). We then apply four fixed process conditions, including the original shift, to the same 12 held-out targets. Each condition has an independent noisy diagnostic observation. We compare open-loop physics, nominal and robust planners, calibrated conventional physics, and the adaptive margin planner. The calibrated physics control isolates the benefit of calibration from the new objective.',y)-10
y=text('<b>Primary metric:</b> intersection over union (IoU) between desired and developed binary masks; higher is better. The 48 layout-condition combinations are not 48 independent geometries.',y,9.6,13)
footer(1);c.showPage()
y=title('Results and reproducibility','Synthetic evidence, not a fabricated device')
y=image('adaptive_scores.png',y,204)
y=text(f'Figure 2. Mean IoU across 12 layouts per process condition. Across all four conditions, the adaptive planner achieves {mean(adapt):.3f}, compared with {mean(rob):.3f} for open-loop robust planning and {mean(phys):.3f} for calibrated physics.',y,9.2,12)-15
y=sec('What changed under the original shift?',y)
a=p[0]['estimated'];q=p[0]['true']
y=text(f'Noisy calibration recovered drift ({a["dx"]}, {a["dy"]}) pixels, gain {a["gain"]:.3f} and core width {a["core"]:.3f} nm (simulated ground truth: {q["dx"]}, {q["dy"]}; {q["gain"]:.2f}; {q["core"]:.2f} nm). Mean IoU rose from {lookup[conds[0],base]:.3f} for open-loop conventional physics to {lookup[conds[0],adapt]:.3f} after calibration and replanning. On the original nominal layouts, the uncalibrated margin planner scored 0.966, and 0.983 on unseen bowties.',y)-9
y=image('adaptive_patterns.png',y,114)
y=text('Figure 3. A held-out dot pattern under the official shift. The final panel is scenario agreement, not a calibrated statistical probability; intermediate colors indicate sensitivity to uncertainty.',y,8.5,11)-14
y=sec('Limitations and next steps',y)
y=text('The method assumes access to a quantitative exposure proxy, integer drift, and a reduced-order scattering model. Its calibration does not estimate halo changes; the mismatched-halo condition tests this limitation. No microscope data or hardware was used, and no physical dwell settings are claimed. Additional dose and compute are required. Real exposure-proxy calibration, fractional drift and independent specimens are needed before physical use.',y,9.6,13)-10
y=text('<b>Reproducibility.</b> Source, test cases, calibration estimates, per-case scores and the simulator are included. Upstream: K. Elibol, TwinLitho, commit 4c700eb (MIT), github.com/KenanElibol/TwinLitho. AI assistance was used for implementation and report preparation.',y,8.8,12)
assert y>43,y
footer(2);c.showPage();c.save()
# captioned video storyboard; new evidence
F=ROOT/'adaptive_frames';F.mkdir(exist_ok=True)
def frame(i,heading,lines,img=None):
    fig=plt.figure(figsize=(12.8,7.2),dpi=100,facecolor='#f6f7f5')
    fig.text(.065,.92,'LITHOGUARD  /  MICROSCOPY HACKATHON 3',fontsize=12,color=teal,weight='bold')
    fig.text(.065,.81,heading,color=ink,fontsize=29,weight='bold')
    for j,line in enumerate(lines):fig.text(.065,.73-j*.055,line,color=ink,fontsize=16)
    if img:
        ax=fig.add_axes([.065,.10,.87,.44]);ax.imshow(plt.imread(R/img));ax.axis('off')
    fig.text(.065,.035,'Synthetic simulation • Challenge 3.21 • AI-assisted research prototype',color='#61717b',fontsize=10)
    fig.savefig(F/f'{i:02}.png');plt.close(fig)
frame(1,'The problem: process drift',['A dose plan that works in the nominal digital twin can fail when','beam drift, gain or scattering changes.','Our idea: measure a separate diagnostic pattern, then replan.'],'adaptive_patterns.png')
frame(2,'A diagnostic pattern anchors the twin',['Four asymmetric features make translation identifiable.','Fit drift, gain and core width from a noisy exposure proxy.','The estimator never receives the true process parameters.'],'calibration_example.png')
frame(3,'Optimize what actually matters',['The developed mask depends on an exposure threshold.','The margin loss penalizes pixels on the wrong side of it.','Use bounded physics gradients; inspect scenario disagreement.'],'adaptive_patterns.png')
frame(4,'A fair comparison',['12 held-out targets across four process conditions.','A calibrated conventional physics control separates','calibration benefits from the new margin objective.'],'adaptive_scores.png')
frame(5,'Feedback makes the difference',[f'Official shift: mean IoU {lookup[conds[0],base]:.3f} (open-loop physics) → {lookup[conds[0],adapt]:.3f} (adaptive).',f'Across conditions: {mean(adapt):.3f} adaptive vs {mean(phys):.3f} calibrated physics.','All metrics are measured in the original reduced-order simulator.'],'adaptive_scores.png')
frame(6,'Where the method can fail',['Requires a continuous exposure proxy; not a physical measurement.','Halo changes are not estimated; the mismatch test matters.','Scenario agreement is sensitivity, not statistical confidence.'],'adaptive_patterns.png')
frame(7,'A reproducible feedback-loop prototype',['Source code, noisy calibration observations and all test scores included.','Next steps: validate a real exposure proxy and fractional beam drift.','Built on the MIT-licensed TwinLitho simulator.'])

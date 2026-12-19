import json, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
import textwrap
ROOT=Path(__file__).parent; R=ROOT/'results'; OUT=ROOT/'outputs_v1'; OUT.mkdir(exist_ok=True)  # v1.1 fix: was ROOT.parent (outside the project)
summary=json.loads((R/'summary.json').read_text()); v=json.loads((R/'virtual_summary.json').read_text())
rows={(r['split'],r['method']):r for r in summary}
splits=['Held-out layouts','Unseen bowties','Process shift']
names=['Uniform','Physics 35','Physics 70','ML','ML + refine 5','LithoGuard nominal','LithoGuard robust']
names=[x for x in names if (splits[0],x) in rows]
bg='#101e2e'; teal='#007f80'; violet='#7556c7'
def plot_benchmark():
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    names2=['Uniform','Physics 35','Physics 70','ML','ML + refine 5','LithoGuard nominal','LithoGuard robust']
    names2=[x for x in names2 if x in names]
    cols=['#d3dce4','#8396ab','#abbaaf','#a9a0c4','#c1b8d9','#007f80','#7556c7']
    x=np.arange(3);w=.115
    for i,(name,col) in enumerate(zip(names2,cols)):
        vals=[rows[s,name]['IoU'] for s in splits]
        ax.bar(x+(i-(len(names2)-1)/2)*w,vals,w,label=name,color=col)
        if name.startswith('LithoGuard'):
            for j,val in enumerate(vals):ax.text(x[j]+(i-(len(names2)-1)/2)*w,val+.023,f'{val:.2f}',ha='center',fontsize=9,color=col,weight='bold')
    ax.set(xticks=x,xticklabels=splits,ylim=(0,1.12),ylabel='Mean intersection over union (IoU)')
    ax.spines[['top','right']].set_visible(False);ax.yaxis.grid(alpha=.15);ax.set_axisbelow(True)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncols=4,fontsize=8,frameon=False)
    fig.savefig(R/'benchmark.png',dpi=170);plt.close(fig)
def panelset(path,panels):
    fig,axes=plt.subplots(1,len(panels),figsize=(10,2.6),layout='constrained')
    for ax,(a,title,cmap) in zip(axes,panels):
        ax.imshow(a,cmap=cmap,origin='lower',interpolation='nearest',extent=(0,40,0,40),**({'vmin':-1,'vmax':1} if cmap=='coolwarm' else {}))
        ax.set_title(title,fontsize=10,weight='bold');ax.set_xticks([]);ax.set_yticks([])
    fig.savefig(path,dpi=180);plt.close(fig)
plot_benchmark()
b=np.load(R/'bowtie_example.npz');fail=np.load(R/'failure_case.npz')
panelset(R/'bowtie.png',[(b['target'],'Target','gray'),(b['Physics 35_mask'],'Physics 35','gray'),(b['LithoGuard nominal_dose'],'Optimized dose','magma'),(b['LithoGuard nominal_mask'],'Developed','gray'),(b['LithoGuard nominal_mask'].astype(float)-b['target'],'Error: blue - red +','coolwarm')])
panelset(R/'failure.png',[(fail['target'],'Target','gray'),(fail['dose'],'Robust dose','magma'),(fail['nominal'],'Nominal','gray'),(fail['shifted'],'Shifted','gray'),(fail['shifted'].astype(float)-fail['target'],'Error: blue - red +','coolwarm')])
vd=np.load(R/'virtual_demo.npz')
panelset(R/'virtual.png',[(vd['target'],'Target','gray'),(vd['planned'],'Planned dose','magma'),(vd['delivered'],'Delivered dose','magma'),(vd['pattern'],'Virtual result','gray')])
# concise PDF report, two pages
pdf=OUT/'LithoGuard_Summary.pdf';c=canvas.Canvas(str(pdf),pagesize=A4)
W,H=A4; margin=42
def para(text,x,y,width=W-84,size=10,leading=14):
    style=ParagraphStyle('p',fontName='Helvetica',fontSize=size,leading=leading,textColor=colors.HexColor(bg))
    p=Paragraph(text,style);_,h=p.wrap(width,1000);p.drawOn(c,x,y-h);return y-h
def header(kicker,title,subtitle,page):
    c.setFillColor(colors.HexColor(bg));c.rect(0,H-116,W,116,fill=1,stroke=0)
    c.setFillColor(colors.HexColor('#6ee7d9'));c.setFont('Helvetica-Bold',10);c.drawString(margin,H-28,kicker)
    c.setFillColor(colors.white);c.setFont('Helvetica-Bold',26);c.drawString(margin,H-62,title)
    c.setFillColor(colors.HexColor('#d3dce4'));c.setFont('Helvetica',11);c.drawString(margin,H-84,subtitle)
    c.setFillColor(colors.HexColor('#64748b'));c.setFont('Helvetica',8);c.drawString(margin,25,'ML for Microscopy Hackathon 3 | Challenge 3.21 | Synthetic benchmark');c.drawRightString(W-margin,25,str(page))
def sec(title,y):
    c.setFillColor(colors.HexColor(teal));c.setFont('Helvetica-Bold',13);c.drawString(margin,y,title);return y-9
header('LITHOGUARD  /  PROJECT SUMMARY','Threshold-aware lithography','Physics-informed, robust inverse dose planning',1)
y=H-138
y=para('<b>Problem.</b> Electron-beam scattering and process drift can distort nanoscale layouts. The baseline matches a continuous exposure target, while the benchmark scores the thresholded developed mask. LithoGuard directly penalizes wrong-side exposure and adds a robustness mode for uncertain process conditions.',margin,y)-22
y=sec('01  Method',y)
y=para('The nominal planner minimizes a class-balanced squared hinge loss around the normalized development threshold of 1. Dose is constrained to [0, 4]. L-BFGS-B uses the simulator adjoint for gradients and a small dose penalty. The robust planner adds four symmetric one-pixel drift scenarios with modest gain and scattering perturbations; the true shifted evaluator is never passed to the planner. No neural network is claimed.',margin,y)-22
y=sec('02  Evaluation',y)
y=para('Official original notebook protocol: 80 x 80 masks, 0.5 nm pixels, 36 training layouts for the ML baseline, 12 held-out layouts, 8 unseen bowties and 12 shifted-process cases. All tested methods use the same masks and simulator. The original TwinLitho Python module is included with its MIT notice. The independent reconstruction matched the original module on 12 test geometries.',margin,y)-20
y=sec('03  Results | mean IoU (higher is better)',y)
# table
y-=9
colx=[margin,margin+210,margin+310,margin+402]
c.setFillColor(colors.HexColor(bg));c.roundRect(margin,y-21,W-84,21,3,fill=1,stroke=0)
c.setFont('Helvetica-Bold',8);c.setFillColor(colors.white)
for x,s in zip(colx,['Method','Held-out','Bowties','Shifted']):c.drawString(x+6,y-14,s)
y-=21
for i,name in enumerate(names):
    c.setFillColor(colors.HexColor('#ecf6f4' if name.startswith('LithoGuard') else '#f1f5f9' if i%2==0 else '#ffffff'))
    c.rect(margin,y-19,W-84,19,fill=1,stroke=0);c.setFillColor(colors.HexColor(bg));c.setFont('Helvetica-Bold' if name.startswith('LithoGuard') else 'Helvetica',9)
    c.drawString(margin+6,y-13,name)
    for x,s in zip(colx[1:],splits):c.drawString(x+6,y-13,f"{rows[s,name]['IoU']:.3f}")
    y-=19
y-=12
c.drawImage(str(R/'bowtie.png'),margin,y-120,width=W-84,height=115,preserveAspectRatio=True,anchor='c')
y-=128
para('Example: unseen bowtie, seed 200. Error map distinguishes missed exposure (negative) and unintended exposure (positive). This is simulated, not fabricated.',margin,y,size=8.5,leading=11)
c.showPage()
header('LITHOGUARD  /  EVALUATION','What the results mean','Trade-offs, virtual execution and reproducibility',2)
y=H-139
c.drawImage(str(R/'benchmark.png'),margin,y-220,width=W-84,height=215,preserveAspectRatio=True,anchor='c');y-=230
y=sec('04  Trade-offs and a failure case',y)
r=rows['Held-out layouts','LithoGuard robust'];n=rows['Held-out layouts','LithoGuard nominal'];p=rows['Held-out layouts','Physics 35']
y=para(f'Nominal planning provides the highest nominal fidelity (IoU {n["IoU"]:.3f}); robust planning improves shifted IoU to {rows["Process shift","LithoGuard robust"]["IoU"]:.3f}, but sacrifices nominal fidelity. Mean dose on held-out layouts: {p["mean_dose"]:.3f} baseline, {n["mean_dose"]:.3f} nominal and {r["mean_dose"]:.3f} robust. Mean CPU planning time: {p["ms"]:.0f}, {n["ms"]:.0f} and {r["ms"]:.0f} ms respectively (this environment only). Robust mode uses more forward evaluations; a 70-step physics control is included, not a fully matched compute budget.',margin,y)-14
c.drawImage(str(R/'failure.png'),margin,y-107,width=W-84,height=105,preserveAspectRatio=True,anchor='c');y-=112
y=para('Worst shifted robust case selected from the test results. The large held-out shift remains difficult: this is improved robustness, not solved robustness.',margin,y,size=9,leading=12)-17
y=sec('05  Virtual execution and reproducibility',y)
y=para(f'Virtual serpentine execution quantizes normalized dose to 0.04 per abstract dwell tick: {v["command_count"]} commands, dose RMSE {v["dose_rmse"]:.4f}, planned/delivered IoU {v["planned_iou"]:.3f}/{v["delivered_iou"]:.3f}. All outputs are simulation-only, not calibrated instrument instructions. Run the included Python scripts and inspect CSV results. No external API or paid compute was used. Source: Kenan Elibol, TwinLitho, commit 4c700eb, github.com/KenanElibol/TwinLitho (MIT).',margin,y,size=9,leading=12)
c.showPage();c.save()
# compact demo storyboard with real figures, no voice
FR=ROOT/'video_frames';FR.mkdir(exist_ok=True)
def frame(i,title,lines,img=None,foot='Simulation only | TwinLitho challenge 3.21'):
    fig=plt.figure(figsize=(12.8,7.2),dpi=100,facecolor=bg)
    fig.text(.065,.91,'LITHOGUARD',color='#64dfd4',fontsize=18,weight='bold')
    fig.text(.065,.81,title,color='white',fontsize=31,weight='bold')
    start=.74
    for k,line in enumerate(lines):fig.text(.065,start-k*.055,line,color='#e2e8f0',fontsize=16)
    if img:
        ax=fig.add_axes([.065,.09,.87,.46 if len(lines)>2 else .49]);ax.imshow(plt.imread(img));ax.axis('off')
    fig.text(.065,.035,foot,color='#a5b6c8',fontsize=11)
    fig.savefig(FR/f'{i:02}.png',facecolor=bg);plt.close(fig)
frame(1,'The fabrication problem',['Electron scattering blurs narrow structures.','Beam drift and gain variation further distort the pattern.','Goal: match the desired nanoscale mask with bounded dose.'],R/'bowtie.png')
frame(2,'A threshold-aware optimizer',['Use the development threshold directly, not only exposure error.','Optimize dose with bounded L-BFGS-B and simulator gradients.','Robust mode averages four plausible drift/scattering scenarios.'])
frame(3,'Tested on the original benchmark',['12 held-out layouts, 8 unseen bowties, 12 shifted-process cases.','All methods use the same targets and original TwinLitho simulator.','Higher IoU means better pattern agreement.'],R/'benchmark.png')
frame(4,'Near-perfect nominal reconstruction',[f'Held-out IoU: {rows[splits[0],"Physics 35"]["IoU"]:.3f} baseline → {rows[splits[0],"LithoGuard nominal"]["IoU"]:.3f} nominal.',f'Unseen bowties: {rows[splits[1],"LithoGuard nominal"]["IoU"]:.3f}.','The optimizer preserves fine features in this synthetic setting.'],R/'bowtie.png')
frame(5,'Robustness is a trade-off',[f'Shifted IoU: {rows[splits[2],"Physics 35"]["IoU"]:.3f} baseline → {rows[splits[2],"LithoGuard robust"]["IoU"]:.3f} robust.','Robust mode uses more dose and compute; nominal fidelity drops.','This worst shifted case exposes the remaining limitation.'],R/'failure.png')
frame(6,'Virtual execution, with evidence',[f'{v["command_count"]} virtual scan commands; dose RMSE {v["dose_rmse"]:.4f}.',f'Planned IoU {v["planned_iou"]:.3f} → delivered IoU {v["delivered_iou"]:.3f}.','Reproducible Python code and complete CSV results included.'],R/'virtual.png')
frame(7,'LithoGuard',['A physics-informed inverse design method for nanoscale fabrication.','Demonstrated on synthetic benchmark data, not physical fabrication.','Next: calibration, compute-matched optimization and real-image validation.'],foot='Upstream: Kenan Elibol, TwinLitho (MIT) | AI-assisted student project draft')

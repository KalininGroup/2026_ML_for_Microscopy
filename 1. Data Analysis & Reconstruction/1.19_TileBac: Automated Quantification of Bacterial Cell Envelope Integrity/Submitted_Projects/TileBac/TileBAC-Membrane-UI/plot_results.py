"""Rebuild presentation figures from the two JSON exports with Pillow."""
from pathlib import Path
from statistics import mean
from functools import lru_cache
import json
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent / "results"
out = root / "figures"
out.mkdir(exist_ok=True)
s, r = [json.loads((root / (f+".json")).read_text()) for f in ("summary","results")]
ink, muted, teal, blue, rust = "#122F45","#486176","#007F76","#4968AF","#BD4D28"
grid, paper = "#DEE6EB", "#F5F8FA"
pages = []
@lru_cache(None)
def font(size,bold):
    for base, regular, heavy in [("/System/Library/Fonts/Supplemental","Arial.ttf","Arial Bold.ttf"),
            ("/usr/share/fonts/truetype/dejavu","DejaVuSans.ttf","DejaVuSans-Bold.ttf"),
            ("C:/Windows/Fonts","arial.ttf","arialbd.ttf")]:
        p=Path(base)/(heavy if bold else regular)
        if p.exists(): return ImageFont.truetype(str(p),size*2)
    raise RuntimeError("Install Arial or DejaVu Sans")

def txt(x,y,text,size=24,color=ink,bold=False,anchor="lm"):
    d.text((x*2,y*2),str(text),font=font(size,bold),fill=color,anchor=anchor)
def box(x,y,w,h,c,rad=0):
    d.rounded_rectangle((x*2,y*2,(x+w)*2,(y+h)*2),radius=rad*2,fill=c)
def page(tag,title,desc):
    global im,d
    im=Image.new("RGB",(3200,1800),paper)
    d=ImageDraw.Draw(im)
    box(65,49,32,8,teal,4)
    txt(112,53,"TILEBAC     /     "+tag,21,teal,True)
    txt(64,116,title,48,ink,True)
    txt(66,173,desc,25,muted)
def legend(x,y,name,color):
    box(x,y-8,17,17,color,4)
    txt(x+26,y,name,22,muted)
def axis(x,y,w,h,top,step):
    for v in range(0,top+1,step):
        pos=x+w*v/top
        box(pos,y,1,h,grid)
        txt(pos,y+h+24,v,20,muted,anchor="mm")
def save(name):
    im.save(out/(name+".png"))
    pages.append(im)
def footer(a,b):
    txt(66,805,a,27,ink,True)
    txt(66,853,b,23,muted)

groups=[("Inner signal loss","synthetic_im_signal_validation","intensity_candidates"),
        ("Outer mask omission","synthetic_om_gap_validation","raw_candidates"),
        ("Outer after filtering","synthetic_om_gap_validation","accepted_after_CNR")]
def value(i,split,metric):
    _,key,stage=groups[i]
    rows=[t for t in r[key] if t["split"]==split and t["stage"]==stage]
    assert len(rows)==24
    return mean(t[metric] for t in rows)
page("01     SYNTHETIC VALIDATION","How well did the detector recover injected gaps?",
     "96 injections across both experiments   /   8 cells per split and experiment   /   10, 20 and 40 px per cell")
box(60,220,1480,532,"white",24)
legend(88,267,"Validation",blue)
legend(247,267,"Test",teal)
for x,title,metric,top,step in [(410,"Mean contour F1 (%)","f1",100,25),(1020,"Mean absolute length error (px)","absolute_length_error_px",25,5)]:
    txt(x,267,title,26,ink,True)
    axis(x,315,395,362,top,step)
    for i,(label,_,_) in enumerate(groups):
        y=376+i*120
        if x==410: txt(90,y,label,25,ink,True)
        for offset,split,color in [(-20,"valid",blue),(20,"test",teal)]:
            v=value(i,split,metric)*(100 if metric=="f1" else 1)
            w=395*v/top
            box(x,y+offset-13,w,26,color,min(4,w/2))
            txt(x+w+10,y+offset,f"{v:.2f}",22,color,True)
footer("Contrast filtering reduced outer gap recovery from 99.77% to 8.33% F1 on test injections.",
       "Both outer rows score the same omissions. Only the mask was altered, so biological damage detection remains unverified.")
save("synthetic_recovery")

page("02     REAL CRYO-EM","Which membrane signals survived filtering?",
     "YOLOv11   /   70 TileBac images   /   18 validation and 52 test images")
for x in [60,825]: box(x,220,715,532,"white",24)
txt(90,270,"Candidate gaps across 70 images",28,ink,True)
for x,label,c in [(90,"Retained",teal),(260,"Tile edge",blue),(428,"Low contrast",rust)]:legend(x,323,label,c)
axis(99,395,622,271,150,30)
for i,t in enumerate([a for a in s["artifact_statistics"] if a["source"]=="YOLOv11_Pred"]):
    y=438+143*i
    txt(99,y-63,("Inner" if t["membrane"]=="IM" else "Outer")+f" membrane   ·   {t['total_candidate_breaks']} candidates",23,ink,True)
    x=99
    for key,c in zip(["accepted_breaks","border_artifacts","noise_artifacts"],[teal,blue,rust]):
        v=t[key]
        if v:
            w=622*v/150
            box(x,y-29,w,58,c)
            txt(x+w/2,y,v,21,"white",True,"mm")
            x+=w
txt(855,270,"Segmentation overlap on 52 test images",27,ink,True)
txt(855,323,"Mean Dice score (%)",23,muted)
axis(862,355,543,311,100,25)
audit=[t for t in r["om_representation_audit"] if t["split"]=="test"]
im_dice=next(t["mean_dice"] for t in s["segmentation_split_summary"] if t["split"]=="test" and t["membrane"]=="IM")
for i,(label,val) in enumerate([("Inner mask",im_dice),("Outer mask, raw",mean(t["raw_OM_dice"] for t in audit)),("Outer mask, reconstructed",mean(t["reconstructed_OM_dice"] for t in audit))]):
    y=414+103*i
    txt(862,y-39,label,23,ink,True)
    box(862,y-15,543*val,33,ink,4)
    txt(875+543*val,y,f"{val:.2%}",23,ink,True)
footer("The detector retained 68 inner and 6 outer candidates. Biological damage remains unconfirmed.",
       "Dice measures region overlap. Reconstructing the outer mask changes its geometry and cannot establish local continuity.")
save("real_images")
pages[0].save(out/"TileBac_plots.pdf",save_all=True,append_images=pages[1:],resolution=180,quality=95)

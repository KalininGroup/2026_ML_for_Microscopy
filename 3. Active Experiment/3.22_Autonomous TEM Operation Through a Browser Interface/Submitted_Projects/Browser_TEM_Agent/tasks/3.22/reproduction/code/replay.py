"""Independent, conservative certificate for the exact -60 nm demonstration."""
import argparse
import json
import re
import subprocess
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
REFERENCE=None

def check(path):
    ref=cv2.imread(str(REFERENCE),cv2.IMREAD_GRAYSCALE)
    img=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if ref is None:
        raise ValueError('Missing reference frame')
    if img is None or img.shape!=ref.shape or img.shape!=(800,1280):
        return dict(verified=False,problem='missing frame or different viewport')
    def locate(box):
        x1,y1,x2,y2=box
        scores=cv2.matchTemplate(img,ref[y1:y2,x1:x2],cv2.TM_CCOEFF_NORMED)
        _,score,_,(x,y)=cv2.minMaxLoc(scores)
        return x-x1,y-y1,score
    def similar(x,y,box):
        x1,y1,x2,y2=box
        a=img[y+y1:y+y2,x+x1:x+x2]
        b=ref[y1:y2,x1:x2]
        if a.shape!=b.shape:return 0.
        return float(cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED).item())
    fx,fy,label=locate((16,251,76,268))
    # Match the entire signed value AND unit to a manually read, earlier frame.
    value=similar(fx,fy,(123,252,191,269)) if label>.95 else 0
    gx,gy,goal_label=locate((69,515,303,531))
    def mark(y):
        x1,x2=37+gx,64+gx
        patch=img[515+gy+y:531+gy+y,x1:x2]
        ref_mark=ref[515:531,37:64]
        if patch.shape!=ref_mark.shape:return 0.
        return float(cv2.matchTemplate(patch,ref_mark,cv2.TM_CCOEFF_NORMED).item())
    # Find the second row independently to allow vertical movement/wrapping.
    sx,sy,spread_label=locate((69,531,339,546))
    marked=[mark(0),mark(15+sy-gy)] if min(goal_label,spread_label)>.95 and abs(gx-sx)<=1 else [0.,0.]
    text=''
    if goal_label>.95:
        line=img[gy+499:gy+515,gx+20:gx+124]
        if line.size:
            rendered=cv2.resize(255-line,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
            data=cv2.imencode('.png',rendered)[1].tobytes()
            text=subprocess.run(['tesseract','stdin','stdout','--psm','7'],input=data,capture_output=True,check=True).stdout.decode().strip()
    count=bool(re.search(r'Goals\s*[:;]\s*2\s*/\s*2',text,re.I))
    return dict(verified=bool(count and min(marked)>.93 and value>.96),
                count_readout=text,focus_label_similarity=round(label,4),
                minus60_nm_similarity=round(value,4),goal_mark_similarity=[round(m,4) for m in marked])
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',required=True,type=Path)
    ap.add_argument('frames',nargs='+',type=Path)
    args=ap.parse_args()
    REFERENCE=args.reference
    for p in args.frames:
        print(json.dumps(dict(frame=str(p),**check(p))))

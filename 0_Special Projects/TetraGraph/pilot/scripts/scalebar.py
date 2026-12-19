"""Parse scale-bar text and measure scale-bar length."""
import re, numpy as np, cv2
UNIT={'nm':1e-3,'um':1.0,'µm':1.0,'μm':1.0,'pm':1.0,'mm':1e3}
PAT=re.compile(r'(\d+(?:[.,]\d+)?)\s*(nm|[uµμ]m|mm)\b',re.I)
def parse(text):
    """'10 µm' -> (10.0,'um', 10.0 µm). None if unreadable"""
    if not text: return None
    t=str(text).replace('μ','µ').replace(',','.')
    m=PAT.search(t)
    if not m: return None
    v=float(m.group(1)); u=m.group(2).lower().replace('µ','u')
    return v,u,v*UNIT[u]
def nice(v):
    """Scale-bar values are usually of the form 1,2,5,10,20,25,30,50,100,150,200,250,300,400,500,600"""
    return v in {1,2,3,4,5,10,15,20,25,30,40,50,60,100,150,200,250,300,400,500,600,800}
def find_bars(im,local=False):
    """Candidate long, thin, single-color horizontal segments. List of (x0,y0,x1,y1,kind)"""
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); H,W=g.shape; hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    masks={'white':(g>205)&(hsv[...,1]<70),'black':(g<45),'color':(hsv[...,1]>120)&(hsv[...,2]>90)}
    # thin horizontal lines clearly brighter/darker than the rows above and below (bars inside the info bar, bars on gray background)
    k=max(5,int(0.02*H))|1; bg=cv2.blur(g,(1,3*k)).astype(np.int16); gi=g.astype(np.int16)
    if local: masks['bright_local']=(gi-bg>45); masks['dark_local']=(bg-gi>45)  # off by default: it increased errors in testing
    out=[]; L=max(12,int(0.035*W))
    for kind,m in masks.items():
        m=m.astype(np.uint8)
        op=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((1,L),np.uint8))
        n,lab,st,_=cv2.connectedComponentsWithStats(op,8)
        for x,y,w,h,a in st[1:]:
            if w<L or w>0.92*W or h>max(10,0.03*H) or w/h<5: continue
            if a/(w*h)<0.75: continue
            # drop if the same color extends widely above and below the segment (background strip)
            y0=max(0,y-2*h-2); y1=min(H,y+3*h+2)
            ctx=m[y0:y1,x:x+w].mean()
            if ctx>0.6 and kind in ('white','black'): 
                # may be a segment inside a strip -> drop
                continue
            if any(abs(x-o[0])<=3 and abs(x+w-o[2])<=3 and abs(y-o[1])<=6 for o in out): continue
            out.append((int(x),int(y),int(x+w),int(y+h),kind))
    return out
def pick_bar(bars,text_box,W,H):
    """Segment closest to the scale-text box. If the text position is unknown, the longest one in the bottom 35%."""
    if not bars: return None
    if text_box:
        tx=(text_box[0]+text_box[2])/2; ty=(text_box[1]+text_box[3])/2; th=max(8,text_box[3]-text_box[1]); best=None
        for b in bars:
            bx=(b[0]+b[2])/2; by=(b[1]+b[3])/2
            dx=max(0,max(b[0]-text_box[2],text_box[0]-b[2])); dy=abs(by-ty)
            if dy>4*th or dx>3*th+0.1*W: continue
            d=dx+dy
            if best is None or d<best[0]: best=(d,b)
        return best[1] if best else None
    low=[b for b in bars if b[1]>0.65*H]
    return max(low,key=lambda b:b[2]-b[0]) if low else None

def scale_tokens(toks):
    """OCR tokens of the form 'number+unit'. If number and unit are separate tokens, join neighbours. List of (value in µm, box)"""
    out=[]; toks=sorted(toks,key=lambda t:(t['box'][1],t['box'][0]))
    for i,t in enumerate(toks):
        cand=[(t['text'],t['box'])]
        for u in toks:
            if u is t: continue
            if abs((u['box'][1]+u['box'][3])/2-(t['box'][1]+t['box'][3])/2)<0.6*(t['box'][3]-t['box'][1]) and 0<=u['box'][0]-t['box'][2]<1.5*(t['box'][3]-t['box'][1]):
                cand.append((t['text']+' '+u['text'],[t['box'][0],min(t['box'][1],u['box'][1]),u['box'][2],max(t['box'][3],u['box'][3])]))
        for txt,box in cand:
            txt2=txt.replace('pm','µm').replace('Hm','µm').replace('um','µm').replace('jm','µm').replace('μ','µ')
            p=parse(txt2)
            if p and len(txt)<=14: out.append((p,box,txt)); break
    return out

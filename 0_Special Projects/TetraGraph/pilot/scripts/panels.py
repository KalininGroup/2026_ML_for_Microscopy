"""Panel splitting candidates. P1: white-margin projection (XY-cut), P2: connected components, P3: P2 + cutting seams between touching panels."""
import numpy as np, cv2
def load(path):
    im=cv2.imread(path,cv2.IMREAD_COLOR)
    if im is None:
        from PIL import Image
        im=cv2.cvtColor(np.asarray(Image.open(path).convert('RGB')),cv2.COLOR_RGB2BGR)
    return im
def content_mask(im):
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); return (g<238).astype(np.uint8), g
def fill_ratio(mask,b):
    x0,y0,x1,y1=b; return float(mask[y0:y1,x0:x1].mean())
def gray_frac(im,b):
    x0,y0,x1,y1=b; p=im[y0:y1,x0:x1].astype(int); sat=p.max(2)-p.min(2); return float((sat<22).mean())
def xycut(mask,b,depth=0,minsz=60,gap=4):
    x0,y0,x1,y1=b; sub=mask[y0:y1,x0:x1]
    if sub.size==0: return []
    for axis in (0,1):
        prof=sub.mean(axis=1-axis)  # axis0: rows profile
        empty=prof<0.01
        # find interior empty runs >= gap
        runs=[];s=None
        for i,e in enumerate(empty):
            if e and s is None: s=i
            if (not e) and s is not None: runs.append((s,i)); s=None
        if s is not None: runs.append((s,len(empty)))
        cuts=[(a+c)//2 for a,c in runs if c-a>=gap and a>0 and c<len(empty)]
        if cuts:
            out=[]; prev=0
            for c in cuts+[len(empty)]:
                nb=(x0,y0+prev,x1,y0+c) if axis==0 else (x0+prev,y0,x0+c,y1)
                out+=xycut(mask,nb,depth+1,minsz,gap); prev=c
            return out
    ys,xs=np.where(sub>0)
    if len(ys)==0: return []
    return [(x0+xs.min(),y0+ys.min(),x0+xs.max()+1,y0+ys.max()+1)]
def cc_blocks(mask):
    m=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(m,8)
    return [(int(s[0]),int(s[1]),int(s[0]+s[2]),int(s[1]+s[3])) for s in st[1:]]
def seams(g,b,axis,minseg):
    """Positions of straight boundaries that run end to end inside a block. axis=1: vertical seams (x positions)"""
    x0,y0,x1,y1=b; sub=g[y0:y1,x0:x1].astype(np.int16)
    d=np.abs(np.diff(sub,axis=axis))
    frac=(d>22).mean(axis=1-axis)   # axis=1 -> per column
    n=len(frac); cand=[i for i in range(minseg,n-minseg) if frac[i]>0.55 and frac[i]==frac[max(0,i-3):i+4].max()]
    # white/black divider lines (1-6 px wide) also count as seams
    return cand
def split_seams(g,b,minseg=70,depth=0):
    x0,y0,x1,y1=b
    if depth>4: return [b]
    for axis in (1,0):
        L=(x1-x0) if axis==1 else (y1-y0)
        if L<2*minseg: continue
        cs=seams(g,b,axis,minseg)
        # merge nearby seams
        merged=[]
        for c in cs:
            if merged and c-merged[-1]<minseg: continue
            merged.append(c)
        if merged:
            out=[]; prev=0
            for c in merged+[L]:
                nb=(x0+prev,y0,x0+c+ (1 if c<L else 0),y1) if axis==1 else (x0,y0+prev,x1,y0+c+(1 if c<L else 0))
                out+=split_seams(g,nb,minseg,depth+1); prev=c+1
            return out
    return [b]
def merge_databar(boxes):
    """A thin strip right below a panel (instrument info bar) is merged into the panel above."""
    boxes=sorted(boxes,key=lambda b:(b[1],b[0])); used=[False]*len(boxes); out=[]
    for i,b in enumerate(boxes):
        if used[i]: continue
        x0,y0,x1,y1=b
        for j,c in enumerate(boxes):
            if j==i or used[j]: continue
            cx0,cy0,cx1,cy1=c
            same_col=abs(cx0-x0)<8 and abs(cx1-x1)<8
            if same_col and 0<=cy0-y1<=6 and (cy1-cy0)<0.25*(y1-y0):
                y1=cy1; used[j]=True
        out.append((x0,y0,x1,y1))
    return out
def detect(path,method='P3',min_frac=0.012,min_side=70):
    im=load(path); mask,g=content_mask(im); H,W=g.shape; A=H*W
    if method=='P1': blocks=xycut(mask,(0,0,W,H))
    else: blocks=cc_blocks(mask)
    solid=[b for b in blocks if (b[2]-b[0])>=min_side and (b[3]-b[1])>=min_side*0.5 and fill_ratio(mask,b)>0.80]
    if method=='P3':
        out=[]
        for b in solid: out+=split_seams(g,b)
        solid=merge_databar(out)
    res=[]
    for b in solid:
        w,h=b[2]-b[0],b[3]-b[1]
        if w*h<min_frac*A or w<min_side or h<min_side: continue
        res.append(dict(box=[int(v) for v in b],gray=round(gray_frac(im,b),3),fill=round(fill_ratio(mask,b),3)))
    res.sort(key=lambda r:(round(r['box'][1]/ (H*0.08)),r['box'][0]))
    return res,(W,H)

def seam_profile(g,b,axis):
    x0,y0,x1,y1=b; sub=g[y0:y1,x0:x1].astype(np.int16)
    d=np.abs(np.diff(sub,axis=axis)); return (d>22).mean(axis=1-axis)
def split_equal(g,b,minseg=70,depth=0,thr=0.33):
    """P4: assume equal-size panels; cut where a seam exists at the equal-split positions."""
    x0,y0,x1,y1=b
    if depth>3: return [b]
    for axis in (1,0):
        L=(x1-x0) if axis==1 else (y1-y0)
        if L<2*minseg: continue
        fr=seam_profile(g,b,axis); base=np.median(fr); best=None
        for k in range(2,8):
            if L/k<minseg: break
            w=max(3,int(0.02*L)); pos=[]; ok=True
            for i in range(1,k):
                c=int(round(i*L/k)); lo=max(1,c-w); hi=min(len(fr)-1,c+w)
                j=lo+int(np.argmax(fr[lo:hi])); 
                if fr[j]<max(thr,base*4): ok=False;break
                pos.append(j)
            if ok: best=pos
        if best:
            out=[];prev=0
            for c in best+[L]:
                nb=(x0+prev,y0,x0+c+(1 if c<L else 0),y1) if axis==1 else (x0,y0+prev,x1,y0+c+(1 if c<L else 0))
                out+=split_equal(g,nb,minseg,depth+1,thr); prev=c+1
            return out
    return [b]
def detect4(path,min_frac=0.012,min_side=70):
    im=load(path); mask,g=content_mask(im); H,W=g.shape; A=H*W
    solid=[b for b in cc_blocks(mask) if (b[2]-b[0])>=min_side and (b[3]-b[1])>=min_side*0.5 and fill_ratio(mask,b)>0.80]
    out=[]
    for b in solid: out+=split_equal(g,b)
    res=[]
    for b in merge_databar(out):
        w,h=b[2]-b[0],b[3]-b[1]
        if w*h<min_frac*A or w<min_side or h<min_side: continue
        res.append(dict(box=[int(v) for v in b],gray=round(gray_frac(im,b),3),fill=round(fill_ratio(mask,b),3)))
    res.sort(key=lambda r:(round(r['box'][1]/(H*0.08)),r['box'][0]))
    return res,(W,H)

def split_guided(g,b,m):
    """P5: when this block must be split into m panels, pick the cols x rows split whose boundaries are clearest."""
    x0,y0,x1,y1=b
    if m<=1: return [b],1.0
    fx=seam_profile(g,b,1); fy=seam_profile(g,b,0); best=None
    for r in range(1,m+1):
        if m%r: continue
        c=m//r; sc=[]
        for i in range(1,c):
            p=int(round(i*(x1-x0)/c)); w=max(3,int(0.02*(x1-x0))); sc.append(fx[max(0,p-w):p+w].max())
        for i in range(1,r):
            p=int(round(i*(y1-y0)/r)); w=max(3,int(0.02*(y1-y0))); sc.append(fy[max(0,p-w):p+w].max())
        s=float(np.mean(sc)); cw=(x1-x0)/c; ch=(y1-y0)/r
        if not (0.4<cw/ch<3.0): s*=0.5
        if best is None or s>best[0]: best=(s,r,c)
    s,r,c=best; out=[]
    for j in range(r):
        for i in range(c):
            out.append((x0+round(i*(x1-x0)/c),y0+round(j*(y1-y0)/r),x0+round((i+1)*(x1-x0)/c),y0+round((j+1)*(y1-y0)/r)))
    return out,s
def detect5(path,target,min_frac=0.012,min_side=70):
    im=load(path); mask,g=content_mask(im); H,W=g.shape; A=H*W
    solid=[b for b in cc_blocks(mask) if (b[2]-b[0])>=min_side and (b[3]-b[1])>=min_side and fill_ratio(mask,b)>0.80 and (b[2]-b[0])*(b[3]-b[1])>=min_frac*A and gray_frac(im,b)>0.6]
    k=len(solid)
    if k==0 or target<=k or target%k: return None
    out=[];conf=[]
    for b in solid:
        o,s=split_guided(g,b,target//k); out+=o; conf.append(s)
    if min(conf)<0.25: return None
    res=[dict(box=[int(v) for v in b],gray=round(gray_frac(im,b),3),fill=round(fill_ratio(mask,b),3)) for b in out]
    return res
def reading_order(boxes):
    """Top to bottom, then left to right within a row. Rows are grouped by vertical overlap."""
    idx=sorted(range(len(boxes)),key=lambda i:boxes[i][1]); rows=[]
    for i in idx:
        b=boxes[i]
        for r in rows:
            a=boxes[r[0]]
            if min(a[3],b[3])-max(a[1],b[1])>0.5*min(a[3]-a[1],b[3]-b[1]): r.append(i);break
        else: rows.append([i])
    return [i for r in rows for i in sorted(r,key=lambda i:boxes[i][0])]

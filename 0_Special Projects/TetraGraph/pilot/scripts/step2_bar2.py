"""Final scale-bar length candidate B5: segment closest to the text position (RapidOCR token -> else Qwen-7B box -> else Qwen-32B box)."""
import csv,json,sys,cv2,numpy as np,os
sys.path.insert(0,'/work/pilot/scripts'); import scalebar as sb
R='/work/pilot/'; rows=[r for r in csv.DictReader(open(R+'data/panels.csv')) if r['x0']!='']
V32=json.load(open(R+'data/step2_vcropBall_qwen25vl32b.json')); V7=json.load(open(R+'data/step2_vcropBall_qwen25vl7b.json')); OC=json.load(open(R+'data/step2_ocr_rapid.json'))
def vb(v):
    bb=v.get('bar_bbox'); return bb if (isinstance(bb,list) and len(bb)==4 and all(isinstance(x,(int,float)) for x in bb)) else None
import sys as _s
MODE=_s.argv[1] if len(_s.argv)>1 else 'near'
def near(bars,box,W,H,lim):
    if MODE=='hybrid':
        c=[b for b in bars if (max(0,box[0]-b[2],b[0]-box[2])**2+max(0,box[1]-b[3],b[1]-box[3])**2)**.5<=lim]
        if not c: return None
        n=min(c,key=lambda b:((max(0,box[0]-b[2],b[0]-box[2])**2+max(0,box[1]-b[3],b[1]-box[3])**2)**.5,-(b[2]-b[0]))); lg=max(c,key=lambda b:b[2]-b[0])
        # if the closest segment is too short for the text width (likely a glyph stroke), use the longest nearby segment
        return lg if ((n[2]-n[0])<0.3*(box[2]-box[0]) and (n[2]-n[0])<0.6*(lg[2]-lg[0])) else n
    if MODE=='longest':
        c=[b for b in bars if (max(0,box[0]-b[2],b[0]-box[2])**2+max(0,box[1]-b[3],b[1]-box[3])**2)**.5<=lim]
        return max(c,key=lambda b:b[2]-b[0]) if c else None
    best=None
    for b in bars:
        cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2
        dx=max(0,box[0]-b[2],b[0]-box[2]); dy=max(0,box[1]-b[3],b[1]-box[3]); d=(dx*dx+dy*dy)**.5
        if d<=lim and (best is None or d<best[0]-2 or (abs(d-best[0])<=2 and b[2]-b[0]>best[1][2]-best[1][0])): best=(d,b)
    return best[1] if best else None
out={}
for r in rows:
    pid=r['panel_id']; im=cv2.imread(R+f"data/panels/{pid.replace(chr(47),'__')}.png"); H,W=im.shape[:2]; bars=sb.find_bars(im)
    t7=sb.parse(V7[pid].get('scale_text')); t32=sb.parse(V32[pid].get('scale_text'))
    text=None; tstat='none'
    if t7 and t32 and abs(t7[2]-t32[2])<1e-9: text=t7; tstat='both models agree'
    elif t7 or t32: tstat='models disagree'
    picks={}
    toks=sb.scale_tokens(OC.get(pid,[]))
    if text: toks=[t for t in toks if abs(t[0][2]-text[2])<1e-9] or []
    if toks:
        tb=toks[0][1]; th=tb[3]-tb[1]; picks['ocr']=near(bars,tb,W,H,2.5*th+0.02*W)
    for tag,V in (('v7',V7),('v32',V32)):
        bb=vb(V[pid])
        if bb: picks[tag]=near(bars,bb,W,H,0.05*max(W,H))
    lens={k:(b[2]-b[0]) for k,b in picks.items() if b}
    final=None; how=''
    ks=list(lens)
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            if abs(lens[ks[i]]-lens[ks[j]])<=max(2,0.04*lens[ks[i]]): final=picks[ks[i]]; how=ks[i]+'='+ks[j]; break
        if final: break
    single=picks.get('ocr') or None
    out[pid]=dict(W=W,H=H,text=text,text_status=tstat,lens=lens,bar=list(final) if final else None,how=how,bar_ocr_only=list(single) if single else None)
json.dump(out,open(R+'data/step2_bars2.json','w'))
n=len(out); T=[o for o in out.values() if o['text']]
print('panels',n,'| text: both models agree',len(T),'disagree',sum(1 for o in out.values() if o['text_status']=='models disagree'),'none',sum(1 for o in out.values() if o['text_status']=='none'))
print('bars among text-agree panels: both methods agree',sum(1 for o in T if o['bar']),'OCR method only',sum(1 for o in T if not o['bar'] and o['bar_ocr_only']),'not found',sum(1 for o in T if not o['bar'] and not o['bar_ocr_only']))
ids=json.load(open(R+'eval/step2_scale_sample_ids.json'))[:36]; os.makedirs(R+'eval/step2_bar2_sheets',exist_ok=True)
C,Rr,Wc,Hc=4,3,560,440
for s in range(0,36,12):
    sheet=np.full((Rr*Hc,C*Wc,3),255,np.uint8)
    for k,pid in enumerate(ids[s:s+12]):
        im=cv2.imread(R+f"data/panels/{pid.replace(chr(47),'__')}.png"); o=out[pid]; h,w=im.shape[:2]
        sc=min((Wc-10)/w,(Hc-40)/h); im=cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)
        for b,col,off in ((o['bar'],(0,0,255),4),(o['bar_ocr_only'] if not o['bar'] else None,(255,0,255),4)):
            if b: cv2.rectangle(im,(int(b[0]*sc),int(b[1]*sc)-off),(int(b[2]*sc),int(b[3]*sc)+off),col,2)
        x=(k%C)*Wc;y=(k//C)*Hc; sheet[y+30:y+30+im.shape[0],x+5:x+5+im.shape[1]]=im
        cv2.putText(sheet,f"#{s+k} text={o['text'][0] if o['text'] else None}{o['text'][1] if o['text'] else ''} lens={o['lens']} {o['how']}",(x+4,y+20),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,0,200),1)
    cv2.imwrite(R+f'eval/step2_bar2_sheets/sheet_{s//12}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,90])

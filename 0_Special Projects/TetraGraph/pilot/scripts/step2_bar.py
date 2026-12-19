import csv,json,sys,cv2,numpy as np,os
sys.path.insert(0,'/work/pilot/scripts'); import scalebar as sb
R='/work/pilot/'; rows=[r for r in csv.DictReader(open(R+'data/panels.csv')) if r['x0']!='']
V32=json.load(open(R+'data/step2_vcropBall_qwen25vl32b.json')); V7=json.load(open(R+'data/step2_vcropBall_qwen25vl7b.json'))
out={}
for r in rows:
    pid=r['panel_id']; im=cv2.imread(R+f"data/panels/{pid.replace(chr(47),'__')}.png"); H,W=im.shape[:2]
    bars=sb.find_bars(im); o=dict(W=W,H=H,n_bars=len(bars))
    for tag,V in (('32',V32),('7',V7)):
        bb=V[pid].get('bar_bbox'); bb=bb if (isinstance(bb,list) and len(bb)==4 and all(isinstance(x,(int,float)) for x in bb)) else None
        o['vbox'+tag]=bb; o['B3_'+tag]=(bb[2]-bb[0]) if bb else None
        # segments overlapping or near the VLM box
        best=None
        if bb:
            for b in bars:
                cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2; dx=max(0,bb[0]-cx,cx-bb[2]); dy=max(0,bb[1]-cy,cy-bb[3]); d=dx+dy
                if d<=0.06*max(W,H) and (best is None or (d,-(b[2]-b[0]))<(best[0],-(best[1][2]-best[1][0]))): best=(d,b)
        o['B1_'+tag]=list(best[1]) if best else None
    low=sb.pick_bar(bars,None,W,H); o['B2']=list(low) if low else None
    out[pid]=o
json.dump(out,open(R+'data/step2_bars.json','w'))
n=len(out); print('panels',n,'B1 (32B position + segment)',sum(1 for o in out.values() if o['B1_32']),'B1(7B)',sum(1 for o in out.values() if o['B1_7']),'B2 (longest segment at bottom)',sum(1 for o in out.values() if o['B2']),'B3 32B box',sum(1 for o in out.values() if o['B3_32']),'7B',sum(1 for o in out.values() if o['B3_7']))
ids=json.load(open(R+'eval/step2_scale_sample_ids.json'))[:36]; os.makedirs(R+'eval/step2_bar_sheets',exist_ok=True)
C,Rr,Wc,Hc=4,3,560,440
for s in range(0,36,12):
    sheet=np.full((Rr*Hc,C*Wc,3),255,np.uint8)
    for k,pid in enumerate(ids[s:s+12]):
        im=cv2.imread(R+f"data/panels/{pid.replace(chr(47),'__')}.png"); o=out[pid]; h,w=im.shape[:2]
        sc=min((Wc-10)/w,(Hc-40)/h); im=cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)
        def dr(b,col,off):
            if b: cv2.rectangle(im,(int(b[0]*sc),int(b[1]*sc)-off),(int(b[2]*sc),int(b[3]*sc)+off),col,2)
        dr(o['vbox32'],(0,200,0),6); dr(o['vbox7'],(255,160,0),9); dr(o['B2'],(255,0,255),3); dr(o['B1_32'],(0,0,255),1)
        x=(k%C)*Wc;y=(k//C)*Hc; sheet[y+30:y+30+im.shape[0],x+5:x+5+im.shape[1]]=im
        f=lambda b:int(b[2]-b[0]) if b else '-'
        cv2.putText(sheet,f"#{s+k} B1={f(o['B1_32'])} B1_7={f(o['B1_7'])} B2={f(o['B2'])} v32={f(o['vbox32'])} v7={f(o['vbox7'])}",(x+4,y+20),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,200),1)
    cv2.imwrite(R+f'eval/step2_bar_sheets/sheet_{s//12}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,90])

import csv,json,random,cv2,numpy as np,os
R='/work/pilot/'; M=[r for r in csv.DictReader(open(R+'data/measurements.csv')) if r.get('value_px') not in (None,'')]
random.seed(9); by={}
for r in M: by.setdefault((r['technique'],r['status']),[]).append(r)
keys=sorted(by); sample=[]
while len(sample)<32:
    for k in keys:
        if by[k] and len(sample)<32: sample.append(by[k].pop(random.randrange(len(by[k]))))
json.dump([r['panel_id'] for r in sample],open(R+'eval/step4_overlay_sample_ids.json','w')); os.makedirs(R+'eval/step4_overlay_sheets',exist_ok=True)
C,Rr,W,H=2,4,1100,330
for s in range(0,32,8):
    sheet=np.full((Rr*H,C*W,3),255,np.uint8)
    for k,r in enumerate(sample[s:s+8]):
        im=cv2.imread(R+f"data/step4_overlays/{r['panel_id'].replace(chr(47),'__')}.jpg"); sc=min((W-10)/im.shape[1],(H-30)/im.shape[0]); im=cv2.resize(im,None,fx=sc,fy=sc)
        x=(k%C)*W;y=(k//C)*H; sheet[y+26:y+26+im.shape[0],x+5:x+5+im.shape[1]]=im
        cv2.putText(sheet,f"#{s+k} {r['technique']} {r['status']} val={float(r['value_px']):.3g} af={r['area_fraction']} n={r['n']}",(x+4,y+18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,200),1)
    cv2.imwrite(R+f'eval/step4_overlay_sheets/sheet_{s//8}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,88])

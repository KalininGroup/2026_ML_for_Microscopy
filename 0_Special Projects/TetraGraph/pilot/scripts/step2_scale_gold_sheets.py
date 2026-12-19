import csv,json,random,cv2,numpy as np,os
R='/work/pilot/'; rows=[r for r in csv.DictReader(open(R+'data/panels.csv')) if r['x0']!='']
random.seed(11); by={}
for r in rows: by.setdefault(r['paper'],[]).append(r)
papers=sorted(by); random.shuffle(papers); sample=[]
while len(sample)<60:
    for p in papers:
        if by[p] and len(sample)<60: sample.append(by[p].pop(random.randrange(len(by[p])))['panel_id'])
json.dump(sample,open(R+'eval/step2_scale_sample_ids.json','w')); os.makedirs(R+'eval/step2_scale_sheets',exist_ok=True)
C,Rr,W,H=4,3,560,460
for s in range(0,60,12):
    sheet=np.full((Rr*H,C*W,3),255,np.uint8)
    for k,pid in enumerate(sample[s:s+12]):
        im=cv2.imread(R+f'data/panels/{pid.replace(chr(47),"__")}.png'); h,w=im.shape[:2]
        sc=min((W-10)/w,270/h); a=cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA if sc<1 else cv2.INTER_CUBIC)
        strip=im[int(h*0.72):]; sc2=min((W-10)/strip.shape[1],150/strip.shape[0]); b=cv2.resize(strip,None,fx=sc2,fy=sc2,interpolation=cv2.INTER_CUBIC)
        x=(k%C)*W;y=(k//C)*H; sheet[y+26:y+26+a.shape[0],x+5:x+5+a.shape[1]]=a; sheet[y+300:y+300+b.shape[0],x+5:x+5+b.shape[1]]=b
        cv2.putText(sheet,f"#{s+k} w={w}",(x+6,y+20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,200),2)
    cv2.imwrite(R+f'eval/step2_scale_sheets/sheet_{s//12}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,88])

import json,csv,sys,cv2,numpy as np,os
sys.path.insert(0,'/work/pilot/scripts'); import panels
R='/work/pilot/'; ids=json.load(open(R+'eval/step2_panel_sample_ids.json'))
gold=[int(r['n_sem_panels']) for r in csv.DictReader(open(R+'eval/gold_step2_panels.csv'))]
items={r['item_id']:r for r in csv.DictReader(open(R+'data/items.csv'))}
for m in ('qwen25vl7b','qwen25vl32b'):
    v=json.load(open(R+f'eval/step2_vbox_{m}.json')); p=[len(v[i]) for i in ids]
    print(m,'exact',sum(a==b for a,b in zip(p,gold)),'/36',p, 'scale_text given',sum(1 for i in ids for q in v[i] if q['scale_text']),'of',sum(p))
    C,Rr,W,H=3,2,740,620; os.makedirs(R+f'eval/step2_vbox_sheets_{m}',exist_ok=True)
    for s in range(0,36,6):
        sheet=np.full((Rr*H,C*W,3),255,np.uint8)
        for k,iid in enumerate(ids[s:s+6]):
            it=items[iid]; im=panels.load(f"/work/figure/{it['paper']}/{it['file']}"); t=max(2,im.shape[1]//400)
            for q in v[iid]:
                x0,y0,x1,y1=q['box']; cv2.rectangle(im,(x0,y0),(x1,y1),(0,160,0),t+1)
                cv2.putText(im,f"{q['label']}|{q['scale_text']}".encode('ascii','replace').decode(),(x0+6,y0+int(16*t)+8),cv2.FONT_HERSHEY_SIMPLEX,0.45*t,(0,0,255),t)
            sc=min((W-10)/im.shape[1],(H-40)/im.shape[0]); im=cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA)
            x=(k%C)*W;y=(k//C)*H; sheet[y+34:y+34+im.shape[0],x+5:x+5+im.shape[1]]=im
            cv2.putText(sheet,f"#{s+k} n={len(v[iid])} gold={gold[s+k]}",(x+6,y+24),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,200),2)
        cv2.imwrite(R+f'eval/step2_vbox_sheets_{m}/sheet_{s//6}.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,82])

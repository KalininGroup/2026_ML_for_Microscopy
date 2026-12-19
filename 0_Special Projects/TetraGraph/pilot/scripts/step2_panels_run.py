import csv, json, sys, os, random
sys.path.insert(0,'/work/pilot/scripts'); import panels, cv2
ROOT='/work'; ft=[r for r in csv.DictReader(open(ROOT+'/pilot/data/figure_types.csv')) if r['has_sem']=='1']
items={r['item_id']:r for r in csv.DictReader(open(ROOT+'/pilot/data/items.csv'))}
out={}
for r in ft:
    it=items[r['item_id']]; p=f"{ROOT}/figure/{it['paper']}/{it['file']}"
    out[r['item_id']]={m:panels.detect(p,m)[0] for m in ('P1','P2','P3')}
json.dump(out,open(ROOT+'/pilot/data/step2_panels_classic.json','w'))
# 36-figure gold sample: draw P3 boxes into contact sheets
random.seed(3); ids=sorted(out); random.shuffle(ids); sample=ids[:36]
json.dump(sample,open(ROOT+'/pilot/eval/step2_panel_sample_ids.json','w'))
os.makedirs(ROOT+'/pilot/eval/step2_panel_sheets',exist_ok=True)
import numpy as np
C=3;R=2;W=740;H=620
for s in range(0,36,C*R):
    sheet=np.full((R*H,C*W,3),255,np.uint8)
    for k,iid in enumerate(sample[s:s+C*R]):
        it=items[iid]; im=panels.load(f"{ROOT}/figure/{it['paper']}/{it['file']}")
        for j,pn in enumerate(out[iid]['P3']):
            x0,y0,x1,y1=pn['box']; col=(0,0,255) if pn['gray']>0.85 else (255,140,0)
            t=max(2,im.shape[1]//400); cv2.rectangle(im,(x0,y0),(x1,y1),col,t+1); cv2.putText(im,str(j+1),(x0+6,y0+int(28*t/2)+10),cv2.FONT_HERSHEY_SIMPLEX,0.6*t,col,t+1)
        sc=min((W-10)/im.shape[1],(H-40)/im.shape[0]); im=cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA)
        x=(k%C)*W; y=(k//C)*H; sheet[y+34:y+34+im.shape[0],x+5:x+5+im.shape[1]]=im
        cv2.putText(sheet,f"#{s+k} n={len(out[iid]['P3'])} gray={sum(1 for p in out[iid]['P3'] if p['gray']>0.85)}",(x+6,y+24),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,200),2)
    cv2.imwrite(f"{ROOT}/pilot/eval/step2_panel_sheets/sheet_{s//(C*R)}.jpg",sheet,[cv2.IMWRITE_JPEG_QUALITY,82])
import collections
for m in ('P1','P2','P3'): print(m,'total panels',sum(len(v[m]) for v in out.values()),'gray panels',sum(sum(1 for p in v[m] if p['gray']>0.85) for v in out.values()),'figs with 0',sum(1 for v in out.values() if not v[m]))

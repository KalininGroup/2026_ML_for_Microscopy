"""Step 1 gold set: sample 120 random figures and make numbered contact sheets."""
import csv, random, os, json
from PIL import Image, ImageDraw
ROOT='/work'; items=[r for r in csv.DictReader(open(ROOT+'/pilot/data/items.csv')) if r['kind']=='fig']
random.seed(7); 
by={}
for r in items: by.setdefault(r['domain'],[]).append(r)
sample=[]
for d,rs in by.items():
    random.shuffle(rs); sample+=rs[:24]
sample=sample[:120]; random.shuffle(sample)
os.makedirs(ROOT+'/pilot/eval/gold_sheets',exist_ok=True)
json.dump([s['item_id'] for s in sample],open(ROOT+'/pilot/eval/gold_sample_ids.json','w'),indent=0)
C=4;R=3;W=560;H=420
for s in range(0,len(sample),C*R):
    sheet=Image.new('RGB',(C*W,R*H),'white'); d=ImageDraw.Draw(sheet)
    for i,it in enumerate(sample[s:s+C*R]):
        im=Image.open(f"{ROOT}/figure/{it['paper']}/{it['file']}").convert('RGB'); im.thumbnail((W-8,H-24))
        x=(i%C)*W; y=(i//C)*H; sheet.paste(im,(x+4,y+20)); d.rectangle([x,y,x+W-1,y+H-1],outline='red'); d.text((x+4,y+3),f"#{s+i}",fill='red')
    sheet.save(f"{ROOT}/pilot/eval/gold_sheets/sheet_{s//(C*R):02d}.jpg",quality=80)
print(len(sample))

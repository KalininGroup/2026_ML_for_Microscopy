import csv, random, os, json, sys
from PIL import Image, ImageDraw
ROOT='/work'; items={r['item_id']:r for r in csv.DictReader(open(ROOT+'/pilot/data/items.csv')) if r['kind']=='fig'}
gold=set(json.load(open(ROOT+'/pilot/eval/gold_sample_ids.json')))
name=sys.argv[1]
if name=='holdout':
    rest=sorted(set(items)-gold); random.seed(11); random.shuffle(rest); sample=rest[:60]
else:
    sample=[i for i in json.load(open(ROOT+'/pilot/data/step1_disagree_ids.json')) if i not in gold]
json.dump(sample,open(f'{ROOT}/pilot/eval/{name}_ids.json','w'))
os.makedirs(f'{ROOT}/pilot/eval/{name}_sheets',exist_ok=True)
C=4;R=3;W=560;H=420
for s in range(0,len(sample),C*R):
    sheet=Image.new('RGB',(C*W,R*H),'white'); d=ImageDraw.Draw(sheet)
    for i,iid in enumerate(sample[s:s+C*R]):
        it=items[iid]; im=Image.open(f"{ROOT}/figure/{it['paper']}/{it['file']}").convert('RGB'); im.thumbnail((W-8,H-24))
        x=(i%C)*W; y=(i//C)*H; sheet.paste(im,(x+4,y+20)); d.rectangle([x,y,x+W-1,y+H-1],outline='red'); d.text((x+4,y+3),f"#{s+i}",fill='red')
    sheet.save(f"{ROOT}/pilot/eval/{name}_sheets/sheet_{s//(C*R):02d}.jpg",quality=80)
print(name,len(sample))

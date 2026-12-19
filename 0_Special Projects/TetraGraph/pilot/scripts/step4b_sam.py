"""Step 4 candidate: segment panels with SAM (automatic mask generation) and save label images. Usage: model_id out_dir"""
import sys,os,json,csv,numpy as np,torch
from PIL import Image
from transformers import pipeline
mid,outd=sys.argv[1:3]; R='/work/pilot/'; os.makedirs(outd,exist_ok=True)
TEN=set(json.load(open(R+'data/step3_papers.json')))
rows=[r for r in csv.DictReader(open(R+'data/panels.csv')) if r['paper'] in TEN and r['x0']!='']
gen=pipeline('mask-generation',model=mid,device=0)
for k,r in enumerate(rows):
    f=outd+'/'+r['panel_id'].replace('/','__')+'.npz'
    if os.path.exists(f): continue
    im=Image.open(R+f"data/panels/{r['panel_id'].replace('/','__')}.png").convert('RGB'); W,H=im.size; s=1024/max(W,H)
    big=im.resize((round(W*s),round(H*s)),Image.BICUBIC) if s>1 else im
    try:
        out=gen(big,points_per_batch=128,points_per_side=48,pred_iou_thresh=0.80,stability_score_thresh=0.88)
        ms=[np.asarray(m) for m in out['masks']]; sc=[float(x) for x in out['scores']]
    except Exception as e:
        print('ERR',r['panel_id'],str(e)[:120],flush=True); ms=[];sc=[]
    lab=np.zeros((big.size[1],big.size[0]),np.uint16)
    for j in sorted(range(len(ms)),key=lambda j:-ms[j].sum()): lab[ms[j]]=j+1
    np.savez_compressed(f,lab=lab,scores=np.array(sc),scale=s if s>1 else 1.0)
    if k%20==0: print(k,len(rows),r['panel_id'],len(ms),flush=True)
print('done')

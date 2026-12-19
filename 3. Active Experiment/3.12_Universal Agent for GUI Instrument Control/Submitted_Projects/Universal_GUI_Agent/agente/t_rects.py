"""Practica: cuantos controles reales cubren los candidatos."""
import sys, json, glob, collections, time
import cv2, numpy as np, rects
tot=collections.Counter(); hit=collections.Counter(); miss=[]
for f in sorted(glob.glob(sys.argv[1])):
    img=cv2.cvtColor(cv2.imread(f.replace(".json",".png")),cv2.COLOR_BGR2RGB); d=json.load(open(f,encoding="utf-8"))
    t=time.time(); c=rects.candidates(img); dt=time.time()-t; n=0
    for e in d:
        tot[e["type"]]+=1
        if any(rects.iou(e["bbox"],b)>=.5 for b in c): hit[e["type"]]+=1; n+=1
        elif e["type"] in("button","text_field","dropdown","checkbox","slider","tab"): miss.append((f[-12:-5],e["type"],e["label"],e["name"][:18],[round(v) for v in e["bbox"]]))
    print(f,"candidatos",len(c),"controles",len(d),"cubiertos",n,"%.2fs"%dt)
print({k:"%d/%d"%(hit[k],tot[k]) for k in tot})
for m in miss[:60]: print(m)

"""Practica: nota de parse_gui sobre capturas guardadas, y en que falla."""
import sys, json, glob, time, pickle, os
import cv2, numpy as np, rects, eyes
from mlm3.gui_agent import score_parse, _label_ok
S=[]
for f in sorted(sum([glob.glob(a) for a in sys.argv[1:] if a!="-v"],[])):
    img=cv2.cvtColor(cv2.imread(f.replace(".json",".png")),cv2.COLOR_BGR2RGB); d=json.load(open(f,encoding="utf-8"))
    pk=f.replace(".json",".ocr.pkl")
    if os.path.exists(pk): ws=pickle.load(open(pk,"rb"))
    else: ws=eyes.read(img,None,2.0); pickle.dump(ws,open(pk,"wb"))
    p=rects.parse(img,ws,"_L2_" in f); m=score_parse(p,d); S.append(m["score"])
    print(os.path.basename(f),"nota %.3f P %.2f R %.2f tipo %.2f etiqueta %.2f"%(m["score"],m["precision"],m["recall"],m["type_acc"],m["label_acc"]))
    if "-v" in sys.argv:
        for e in d:
            q=max(p,key=lambda q:rects.iou(q["bbox"],e["bbox"])); v=rects.iou(q["bbox"],e["bbox"])
            if v<.5: print("   falta",e["type"],e["label"],e["name"],[round(x) for x in e["bbox"]],"iou %.2f"%v)
            elif q["type"]!=e["type"]: print("   tipo",q["type"],"->",e["type"],e["label"],[round(x) for x in e["bbox"]])
            elif _label_ok(q["label"],e) is False: print("   etiqueta",repr(q["label"]),"->",repr(e["label"]),e["name"])
        for q in p:
            if max(rects.iou(q["bbox"],e["bbox"]) for e in d)<.5: print("   sobra",q["type"],repr(q["label"]),[round(x) for x in q["bbox"]])
print("media %.3f  min %.3f (%d)"%(np.mean(S),min(S),len(S)))

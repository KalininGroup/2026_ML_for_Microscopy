"""Practica: t_live.py <gui> semillas... [-v] [-2]: parse_gui en vivo (con la ventana en su sitio) y en que falla."""
import sys, rects
from mlm3 import gui_agent as ga
import banco
import my_agent as A
V="-v" in sys.argv; L=2 if "-2" in sys.argv else 1; a=[x for x in sys.argv[1:] if x not in ("-v","-2")]
PR=ga.start_twins([a[0]])
for s in map(int,a[1:]):
    b=ga.Bench(a[0], ga.PLACEMENTS[s%10], True, "random", s, L); c=ga.Checker(b); ga.prepare(c)
    p=A.parse_gui(b.screen,{"instrument":b.kind,"level":L}); d=ga.gui_elements(b); m=ga.score_parse(p,d)
    print(a[0],s,"nota %.3f P %.2f R %.2f tipo %.2f etiqueta %.2f"%(m["score"],m["precision"],m["recall"],m["type_acc"],m["label_acc"]),flush=True)
    if V:
        for e in d:
            q=max(p,key=lambda q:rects.iou(q["bbox"],e["bbox"])); v=rects.iou(q["bbox"],e["bbox"])
            if v<.5: print("   falta",e["type"],e["label"],e["name"],[round(x) for x in e["bbox"]],"iou %.2f"%v)
            elif q["type"]!=e["type"]: print("   tipo",q["type"],"->",e["type"],e["label"],[round(x) for x in e["bbox"]])
            elif ga._label_ok(q["label"],e) is False: print("   etiqueta",repr(q["label"]),"->",repr(e["label"]),e["name"])
        for q in p:
            if max(rects.iou(q["bbox"],e["bbox"]) for e in d)<.5: print("   sobra",q["type"],repr(q["label"]),[round(x) for x in q["bbox"]])
    b.close()
for q in PR: q.terminate()

"""Practica: nitidez frente a distancia de trabajo a varios aumentos, y si el autoenfoque de la GUI acierta."""
import sys, time; sys.path.insert(0,'.')
import cv2, numpy as np
from mlm3 import gui_agent as ga
import my_agent as A
info={"instrument":"SEM","level":1}
b=ga.Bench("sem", ga.PLACEMENTS[0], True, "random", 202620, 1); c=ga.Checker(b); ga.prepare(c)
g=A.GUI(b.screen, info, "t"); g.maximise(); c.s.Set("DP_COLUMN_CHAMBER_VALVE", 1); g.look(3)
rect=A.live_rect(g.img); print(rect)
c.s.MoveStage(0.065052,0.065026,0.0415,0,0,0); wd0=5.8248e-3
for mag in (27500,60000,120000,240000):
    c.s.Set("AP_MAG",float(mag)); row=[]
    for d in (40,0,-40,20,10,5):
        c.s.Set("AP_WD",wd0+d*1e-6); t=[]
        for i in range(5):
            g.look(0.7); t.append(A.sharpness(g.img,rect)*1e3)
        row.append("%+d: %s"%(d," ".join("%.2f"%v for v in t)))
    print(mag, " | ".join(row), flush=True)
    c.s.Set("AP_WD",wd0+40e-6); g.look(1)
    box,w=g.open_panel("auto"); bt=next(x for x in w if A.key(x.text) in A.AUTOFOCUS); g.click(bt.cx,bt.cy); t0=time.time(); last=""
    while time.time()-t0<60:
        g.look(1); s=[x.text for x in g.read((box[0],box[1],box[2],box[1]+50))]
        if str(s)!=last: print("   %.0fs"%(time.time()-t0), s, flush=True); last=str(s)
        if time.time()-t0>4 and any(k in str(s).lower() for k in ("idle","fail","done")): break
    print("   defocus nm", round(c.defocus_nm()), flush=True)
    cv2.imwrite("caps/t_f%d.png"%mag, cv2.cvtColor(g.img,cv2.COLOR_RGB2BGR))
b.close()

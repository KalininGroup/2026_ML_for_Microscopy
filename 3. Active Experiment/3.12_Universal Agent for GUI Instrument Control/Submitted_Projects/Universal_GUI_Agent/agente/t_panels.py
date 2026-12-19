"""Practica: abre cada panel del TEM con mis propias funciones y guarda su recorte."""
import sys, time
import cv2, numpy as np
from mlm3 import gui_agent as ga
import my_agent as A
gui=sys.argv[1]
for L in sys.argv[2:]:
    lay,seed=(L.split(":")+["1"])[:2]
    b=ga.Bench(gui, ga.PLACEMENTS[0], True, lay, int(seed), 1); c=ga.Checker(b); ga.prepare(c)
    g=A.GUI(b.screen,{"instrument":b.kind},"paneles"); g.maximise(); crops=[]
    for p in ("mag","focus","illum","beam","camera","stage"):
        try:
            t=time.time(); box,ws=g.open_panel(p); g.look(1.4)
            cr=g.img[max(0,box[1]):box[3],max(0,box[0]):box[2]]; crops.append(cr)
            print(lay,p,box,"%.1fs"%(time.time()-t),[w.text for w in ws],flush=True)
        except Exception as e: print(lay,p,"FALLO",repr(e)[:300],flush=True)
    h=max(x.shape[0] for x in crops); M=np.hstack([np.pad(x,((0,h-x.shape[0]),(0,8),(0,0)),constant_values=255) for x in crops])
    cv2.imwrite("caps/pan_%s_%s_%s.png"%(gui,lay,seed),cv2.cvtColor(M,cv2.COLOR_RGB2BGR)); b.close()

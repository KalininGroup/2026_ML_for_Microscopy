"""Practica: que lee el OCR en los paneles de platina y enfoque en varias disposiciones."""
import sys, time; sys.path.insert(0,'.')
import cv2, numpy as np
from mlm3 import gui_agent as ga
import my_agent as A
info={"instrument":"SEM","level":1}; rows=[]
for i,seed in enumerate(map(int,sys.argv[1:])):
    b=ga.Bench("sem", ga.PLACEMENTS[i%3], True, "random", seed, 1); c=ga.Checker(b); ga.prepare(c)
    g=A.GUI(b.screen, info, "t"); g.maximise(); ims=[]
    for p in ("stage","focus","auto","mag"):
        try:
            box,w=g.open_panel(p); x0,y0,x1,y1=map(int,box)
            ims.append(g.img[y0:y1,x0:x1]); print(seed,p,[int(v) for v in box],[x.text for x in w])
        except Exception as e: print(seed,p,repr(e)); ims.append(np.zeros((50,290,3),np.uint8))
    hmax=440; rows.append(np.hstack([cv2.copyMakeBorder(a[:hmax,:296],0,hmax-min(hmax,a.shape[0]),0,300-min(296,a.shape[1]),cv2.BORDER_CONSTANT) for a in ims]))
    b.close()
for k in range(0,len(rows),2): cv2.imwrite("caps/t_panels%d.png"%(k//2), cv2.cvtColor(np.hstack(rows[k:k+2]), cv2.COLOR_RGB2BGR))

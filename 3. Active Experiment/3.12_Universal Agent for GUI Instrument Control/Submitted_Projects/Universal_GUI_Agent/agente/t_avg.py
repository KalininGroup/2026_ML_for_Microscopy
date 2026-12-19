import time, numpy as np, cv2, eyes, tem
from mlm3 import gui_agent as ga
import my_agent as A
b=ga.Bench("tem200", ga.PLACEMENTS[0], True, "zeiss", 1, 1); c=ga.Checker(b); ga.prepare(c)
g=A.GUI(b.screen,{"instrument":"TEM"},"t"); A.acquire_image(b.screen,{"instrument":"TEM"}); A.change_beam_diameter
box,ws=g.open_panel("illum"); r=[q for q in tem.rows_of(ws) if tem.re.search(r"\d+\.\d{2,}$",tem.line(q))][0]
dn,up=tem.buttons_for(g,box,r[-1]); print(dn,up); tem.press(g,up,3,"x"); g.look(2)
t=time.time(); F=[]
for i in range(12): F.append(g.look(0.15)[100:210].copy())
print("12 capturas %.1fs"%(time.time()-t)); F=np.array(F).astype(np.int16)
print("distintas",[int(abs(F[i]-F[0]).mean()*10) for i in range(12)])
sd=F.std(0).max(2); m=F.mean(0)
cv2.imwrite("caps/avg1.png",m[...,::-1].astype(np.uint8)); cv2.imwrite("caps/avg2.png",np.where(sd[...,None]<2,F[0],0)[...,::-1].astype(np.uint8)); cv2.imwrite("caps/avg0.png",F[0][...,::-1].astype(np.uint8))
np.save("caps/F.npy",F.astype(np.uint8))
b.close()

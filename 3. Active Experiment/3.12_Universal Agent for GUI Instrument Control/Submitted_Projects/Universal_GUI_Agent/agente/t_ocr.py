import sys,time,json,cv2,numpy as np
from rapidocr_onnxruntime import RapidOCR
o=RapidOCR()
for f in sys.argv[1:]:
    im=cv2.imread(f)
    for sc in (1,2):
        a=cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)
        t=time.time(); r,_=o(a,use_cls=False); t=time.time()-t
        print(f,im.shape,"x%d"%sc,"%.2fs"%t,len(r or []))
        print(" | ".join("%s@%d,%d"%(x[1],x[0][0][0]/sc,x[0][0][1]/sc) for x in (r or []))[:3500])

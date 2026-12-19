#!/usr/bin/env bash
# mos.sh <carpeta> <filtro> <ultimas n> <columnas> : mosaico de los ultimos pasos en caps/m.png
"${PY:-../.venv/Scripts/python}" - "$@" <<'P'
import cv2,glob,sys,numpy as np
d,f,n,c=sys.argv[1:5]; c=int(c); fs=sorted(glob.glob(f"{d}/*{f}*.png"),key=lambda p:__import__("os").path.getmtime(p))[-int(n):]
print([x[-30:] for x in fs]); k=1920/c/1600
t=[cv2.resize(cv2.imread(x),None,fx=k,fy=k,interpolation=cv2.INTER_AREA) for x in fs]
while len(t)%c: t.append(t[0]*0)
cv2.imwrite("caps/m.png",np.vstack([np.hstack(t[i:i+c]) for i in range(0,len(t),c)]))
P

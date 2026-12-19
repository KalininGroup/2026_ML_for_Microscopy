"""Mosaico de pasos guardados: python mosaic.py salida.png ancho_columnas imagen..."""
import sys, cv2, numpy as np
out, n, fs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
a=[cv2.resize(cv2.imread(f),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA) for f in fs]
while len(a)%n: a.append(a[0]*0)
cv2.imwrite(out, np.vstack([np.hstack(a[i:i+n]) for i in range(0,len(a),n)]))

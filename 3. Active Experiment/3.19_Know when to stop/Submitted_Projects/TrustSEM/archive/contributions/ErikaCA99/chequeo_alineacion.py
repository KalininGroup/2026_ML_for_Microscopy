"""Uso:  python chequeo_alineacion.py RUTA/processed > chequeo_alineacion.csv   (necesita numpy y scipy; tarda ~1 min)
Chequeo extra de alineacion: correlacion de BORDES (magnitud de gradiente) con rango +-20 px.
Pares: BSE-SE (mismo dwell) y controles BSE low-high / SE low-high (misma senal, deben dar ~0)."""
import json, sys, numpy as np
from pathlib import Path
from scipy import ndimage as ndi
d = Path(sys.argv[1]); R = 20
idx = json.loads((d/"index.json").read_text())
def edges(a):
    a = ndi.gaussian_filter(a.astype(np.float32), 2)
    g = ndi.gaussian_gradient_magnitude(a, 1.5); g -= g.mean(); return g / (g.std()+1e-9)
def best(a, b):
    c = 64; A = a[c:-c, c:-c]; res = (0, 0, -9)
    for dy in range(-R, R+1):
        for dx in range(-R, R+1):
            B = b[c+dy:b.shape[0]-c+dy, c+dx:b.shape[1]-c+dx]
            r = float(np.mean(A*B))
            if r > res[2]: res = (dy, dx, r)
    return res
print("roi,par,dy,dx,corr_bordes,corr_en_00")
for reg in idx["regions"]:
    im = {v: edges(np.load(d/"images"/f"{reg['roi']}__{v}.npy")) for v in ["bse_low","bse_high","se_low","se_high"]}
    for p in [("bse_low","se_low"),("bse_high","se_high"),("bse_low","bse_high"),("se_low","se_high")]:
        dy, dx, r = best(im[p[0]], im[p[1]]); c=64
        r0 = float(np.mean(im[p[0]][c:-c,c:-c]*im[p[1]][c:-c,c:-c]))
        print(f"{reg['roi']},{p[0]}-{p[1]},{dy},{dx},{r:.3f},{r0:.3f}")

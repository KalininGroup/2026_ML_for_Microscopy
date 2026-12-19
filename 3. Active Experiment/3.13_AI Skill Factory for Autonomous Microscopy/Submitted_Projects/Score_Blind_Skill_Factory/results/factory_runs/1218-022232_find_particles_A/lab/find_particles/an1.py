import json, numpy as np
from scipy import ndimage as ndi
D = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
imgs = np.load(D + "imgs403.npy"); rec = json.load(open(D + "rec403.json"))
px = 2.936

def prep(a, sig=2.0):
    g = ndi.gaussian_filter(a, sig) - ndi.gaussian_filter(a, 20)
    mad = np.median(np.abs(g)) * 1.4826
    d = np.clip(-g / mad - 3.0, 0, 8)      # dark-only evidence
    return ndi.gaussian_filter(d, 2.0)

def xc(a, b):
    A, B = np.fft.fft2(a), np.fft.fft2(b)
    c = np.real(np.fft.ifft2(A.conj() * B))
    return c

P = [prep(i) for i in imgs]
for j in range(1, len(imgs)):
    tx = (rec[j][4] - rec[0][4]) / px; ty = (rec[j][5] - rec[0][5]) / px
    c = xc(P[0], P[j]); c[0, 0] = 0
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    dy = iy - 1024 if iy > 512 else iy; dx = ix - 1024 if ix > 512 else ix
    s = np.sort(c.ravel())
    print(j, "true shift px (x,y)=(%.0f,%.0f)" % (tx, ty), "peak (dx,dy)=(%d,%d)" % (dx, dy), "q=%.1f" % (c[iy, ix] / s[-20]), "peak/mean-std=%.1f" % ((c[iy, ix] - c.mean()) / c.std()))

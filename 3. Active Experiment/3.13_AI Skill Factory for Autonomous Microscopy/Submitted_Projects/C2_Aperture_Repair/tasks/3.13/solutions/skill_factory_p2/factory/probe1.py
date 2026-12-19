import time, sys
from twin import *
m = connect()
t0 = time.time(); params, tr = bench.prepare(m, "tem_autofocus", 1); print("prepare", time.time() - t0)
for n in (256, 512, 1024):
    d, px, dt = grab(m, n); print(n, "px", px, "dt %.1f" % dt, d.mean(), d.std())
print(truth(m)["defocus_nm"], m.optics.focusing.tem.defocus)

import sys; sys.path.insert(0, "../TEM-view-hackathon-2026/kit")
import temview_kit as tk
m = tk.connect(); m.set(kV=200); m.challenge("corrector-ronch", seed=101)
for v in [10, 40, 60, 100, 500, -500, 5000]:
    m.set(defocus_nm=v); print(v, m.state()["defocus_nm"])
for k in [("A1",(500,0)),("B2",(5000,0)),("A2",(9000,0)),("A3",(80,0))]:
    print(k, m.aberrations(**{k[0]:k[1]}))
print(m.aberrations(Cs_um=500))

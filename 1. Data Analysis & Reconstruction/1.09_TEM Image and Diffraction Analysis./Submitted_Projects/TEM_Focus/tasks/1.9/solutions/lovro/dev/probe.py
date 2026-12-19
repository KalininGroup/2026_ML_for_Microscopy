import numpy as np, csv
from env import *
DD = TV + "/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data"
cases = list(csv.DictReader(open(f"{DD}/cases.csv")))
tem = tk.connect()
tem.set_profile({**tem.profile(), "corrector": False})
def corr(a,b): a=a-a.mean(); b=b-b.mean(); return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
def sim(df, a1=0, ang=0):
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=float(df)); tem.aberrations(A1=(float(a1), float(ang)))
    return tem.acquire().arrays["image"]
c = [x for x in cases if x["part"]=="ctf" and x["counts_per_px"] not in ("50","200","1000")][0]
img = np.load(f"{DD}/{c['file']}")["image"]; print(c)
best = max(((corr(sim(df), img), df) for df in range(-160, -10, 2)))
print("best defocus (no astig)", best)
r = [(corr(sim(best[1], a, ang), img), a, ang) for a in (0, 5, 10, 20, 30, 40) for ang in range(0, 180, 15)]
print(sorted(r)[-3:])

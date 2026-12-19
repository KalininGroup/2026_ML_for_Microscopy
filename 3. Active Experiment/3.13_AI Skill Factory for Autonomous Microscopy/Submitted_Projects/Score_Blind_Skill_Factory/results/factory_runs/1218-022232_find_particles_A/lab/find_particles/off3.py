import numpy as np
from scipy import ndimage as ndi
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
z = np.load(D + "lab79.npz"); d = z["d"]; lab = z["lab"]
film = d[lab == 1]; sd = film.std(); mu = film.mean()
print("film mean/std", mu, sd, "fraction particle", (lab == 2).mean())
L, n = ndi.label(lab == 2)
print("n components", n)
areas = ndi.sum(np.ones_like(d), L, range(1, n + 1))
means = ndi.mean(d, L, range(1, n + 1))
z_ = (means - mu) / (sd / np.sqrt(areas))
for lo, hi in ((5, 20), (20, 80), (80, 300), (300, 5000)):
    s = (areas >= lo) & (areas < hi)
    if s.sum():
        print("area", lo, hi, "n", s.sum(), "mean contrast", ((means[s] - mu)).mean().round(1), "median z", np.median(z_[s]).round(2), "frac z<-3", (z_[s] < -3).mean().round(2))
# what does a 2x2-binned or longer exposure do? noise scales; contrast is fixed

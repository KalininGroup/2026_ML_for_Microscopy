import numpy as np, importlib.util
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022232_find_particles_A/loop3/find_particles/try2/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
yy, xx = np.mgrid[:1024, :1024]
dx, dy = xx - 512, yy - 512
rr = np.hypot(dx, dy)


def corr(a, b, s1, s2, p):
    w = np.outer(np.hanning(1024), np.hanning(1024))
    A = np.fft.fft2((ndi.gaussian_filter(a, s1) - ndi.gaussian_filter(a, s2)) * w)
    B = np.fft.fft2((ndi.gaussian_filter(b, s1) - ndi.gaussian_filter(b, s2)) * w)
    R = B * np.conj(A)
    R = R / (np.abs(R) ** p + 1e-12)
    return np.fft.fftshift(np.fft.ifft2(R).real)


def top(C, k=4, lo=100, hi=600):
    C = np.where((rr >= lo) & (rr <= hi), C, -np.inf).copy()
    med = np.median(C[np.isfinite(C)]); sd = 1.4826 * np.median(np.abs(C[np.isfinite(C)] - med))
    out = []
    for _ in range(k):
        i = np.unravel_index(np.argmax(C), C.shape)
        out.append((int(dx[i]), int(dy[i]), round(float((C[i] - med) / sd), 1)))
        C[np.hypot(dx - dx[i], dy - dy[i]) < 12] = -np.inf
    return out


for seed in (55, 177):
    z = np.load(LAB + "dump_%d.npz" % seed)
    tiles = [S._prep(d) for d in z["imgs"]]
    print("seed", seed)
    for k in (1, 2):
        for (s1, s2, p) in ((2, 25, 0.5), (1.5, 6, 0.5), (1.5, 6, 1.0), (1.0, 4, 0.7), (3, 10, 0.7)):
            print(" tile", k, (s1, s2, p), top(corr(tiles[0], tiles[k], s1, s2, p)))

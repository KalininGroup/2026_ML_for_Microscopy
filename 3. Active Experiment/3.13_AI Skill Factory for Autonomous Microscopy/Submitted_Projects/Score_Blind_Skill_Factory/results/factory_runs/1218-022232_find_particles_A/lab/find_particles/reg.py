import numpy as np, importlib.util
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022232_find_particles_A/loop3/find_particles/try2/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)


def corr(a, b, sig, p):
    w = np.outer(np.hanning(1024), np.hanning(1024))
    A = np.fft.fft2((ndi.gaussian_filter(a, sig) - ndi.gaussian_filter(a, 25)) * w)
    B = np.fft.fft2((ndi.gaussian_filter(b, sig) - ndi.gaussian_filter(b, 25)) * w)
    R = B * np.conj(A)
    R = R / (np.abs(R) ** p + 1e-12)
    return np.fft.fftshift(np.fft.ifft2(R).real)


def peak(C, rmin, rmax):
    yy, xx = np.mgrid[:1024, :1024]
    dx, dy = xx - 512, yy - 512
    r = np.hypot(dx, dy)
    msk = (r >= rmin) & (r <= rmax)
    i = np.unravel_index(np.argmax(np.where(msk, C, -np.inf)), C.shape)
    med = np.median(C); sd = 1.4826 * np.median(np.abs(C - med))
    return (dx[i], dy[i]), (C[i] - med) / sd


for seed in (55, 177):
    z = np.load(LAB + "dump_%d.npz" % seed)
    tiles = [S._prep(d) for d in z["imgs"]]
    print("seed", seed)
    for k in (1, 2):
        for sig in (1.5, 3):
            for p in (1.0, 0.5, 0.0):
                s, zz = peak(corr(tiles[0], tiles[k], sig, p), 150, 600)
                print(" tile", k, "sig", sig, "p", p, s, round(zz, 1))

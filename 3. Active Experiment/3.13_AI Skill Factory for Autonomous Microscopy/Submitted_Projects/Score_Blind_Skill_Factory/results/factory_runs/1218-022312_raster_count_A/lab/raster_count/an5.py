import numpy as np
from scipy import ndimage as ndi
OUT = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
ntrue = {453: 199, 255: 244, 140: 224}


def detect(d, s1, k, dil):
    b = ndi.gaussian_filter(d, s1) - ndi.gaussian_filter(d, 6)
    mad = 1.4826 * np.median(np.abs(b - np.median(b)))
    z = -b / mad
    m = z > k
    if dil:
        m = ndi.binary_dilation(m, iterations=dil)
    lab, n = ndi.label(m)
    return n, lab, z

for seed in (453, 255, 140):
    d = np.load(OUT + "e3_%d_img.npy" % seed).astype(float)
    px = 2.936
    h = int(1000 / px)
    c = d[512 - h:512 + h, 512 - h:512 + h]
    row = []
    for s1 in (1.0, 1.5):
        for k in (5, 6, 7, 8, 10):
            for dil in (0, 2):
                n = detect(d, s1, k, dil)[0]
                # restrict to window
                nn, lab, z = detect(d, s1, k, dil)
                com = np.array(ndi.center_of_mass(lab > 0, lab, np.arange(1, nn + 1))) if nn else np.zeros((0, 2))
                inw = ((com[:, 0] > 512 - h) & (com[:, 0] < 512 + h) & (com[:, 1] > 512 - h) & (com[:, 1] < 512 + h)).sum()
                row.append((s1, k, dil, int(inw)))
    print(seed, ntrue[seed], row)

import numpy as np
from scipy import ndimage as ndi
OUT = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
for df in ["2.0", "3.0", "4.0", "5.0", "6.5", "8.0"]:
    d = np.load(OUT + "s140_df%s.npy" % df).astype(float)[150:-150, 150:-150]  # central 724 px = 2.1um
    area_um2 = (724 * 2.936e-3) ** 2
    out = []
    for s1 in (1.0, 1.5, 2.0):
        b = ndi.gaussian_filter(d, s1) - ndi.gaussian_filter(d, 8)
        mad = 1.4826 * np.median(np.abs(b - np.median(b)))
        row = []
        for k in (3, 4, 5, 6, 8):
            mask = -b > k * mad
            lab, n = ndi.label(mask)
            row.append(n)
        out.append((s1, row))
    print(df, "dens-> expect ~%.0f" % (56 * area_um2), out)

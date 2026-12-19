import sys, numpy as np
from igor2 import binarywave
D = sys.argv[1]
for n in ("topo", "tfp", "shift", "PL_brightness_ROI"):
    a = np.load(f"{D}/{n}.npy"); print(n, a.shape, a.dtype, "min/max", float(np.nanmin(a)), float(np.nanmax(a)), "nan", int(np.isnan(a).sum()))
raw = np.loadtxt(f"{D}/PL_brightness_raw.txt"); print("PL_raw", raw.shape, raw.min(), raw.max())
pk = np.loadtxt(f"{D}/peak1_640nm_histogram_data.txt"); print("peak1", pk.shape, pk[:3])
for n in ("wrinkle705.ibw", "wrinkle_region_kpfm.ibw"):
    w = binarywave.load(f"{D}/{n}")["wave"]
    d = w["wData"]; h = w["wave_header"]
    print(n, d.shape, d.dtype, "sfA", h["sfA"][:3], "labels", [x for x in w["labels"] if x])
    note = w["note"].decode("latin1", "replace")
    for k in ("ScanSize", "FastScanSize", "SlowScanSize", "PointsLines", "ScanPoints", "ScanLines", "ScanAngle", "XOffset", "YOffset", "ScanRate"):
        for line in note.split("\r"):
            if line.startswith(k + ":"): print("   ", line)

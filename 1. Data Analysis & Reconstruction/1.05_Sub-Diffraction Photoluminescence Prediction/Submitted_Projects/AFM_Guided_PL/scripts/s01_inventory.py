import numpy as np
import igor2.binarywave as bw

# --- settings ---
D = "data/"
NPY = ["topo.npy", "tfp.npy", "shift.npy", "PL_brightness_ROI.npy"]
IBW = ["wrinkle705.ibw", "wrinkle_region_kpfm.ibw"]
TRPL = ["peak1", "peak2", "peak3", "valley1", "valley2", "valley3"]

# --- npy maps ---
for name in NPY:
    a = np.load(D + name)
    print(name, a.shape, a.dtype, "min", a.min(), "max", a.max())

# --- raw PL text image ---
raw = np.loadtxt(D + "PL_brightness_raw.txt")
print("PL_raw", raw.shape, raw.min(), raw.max())

# --- igor binary waves: data shape, scaling, channel labels, note ---
for name in IBW:
    w = bw.load(D + name)["wave"]
    hdr = w["wave_header"]
    print("\n==", name, w["wData"].shape)
    print("  sfA (step per axis):", hdr["sfA"][:3], " sfB (offset):", hdr["sfB"][:3])
    print("  labels:", w.get("labels"))
    note = w["note"].decode("latin-1", "ignore")
    keep = []
    for line in note.replace("\r", "\n").split("\n"):
        key = line.split(":")[0]
        if key in ["ScanSize", "FastScanSize", "SlowScanSize", "ScanAngle",
                   "ScanPoints", "ScanLines", "ImagingMode", "XOffset", "YOffset",
                   "ScanRate", "Date", "ImageNote", "NapHeight"]:
            keep.append(line)
    print("  note:", keep)

# --- TRPL traces ---
for name in TRPL:
    t = np.loadtxt(D + name + "_640nm_histogram_data.txt")
    print(name, t.shape, "col0 range", t[0, 0], t[-1, 0], "peak count", t[:, 1].max(),
          "argmax", t[:, 1].argmax())

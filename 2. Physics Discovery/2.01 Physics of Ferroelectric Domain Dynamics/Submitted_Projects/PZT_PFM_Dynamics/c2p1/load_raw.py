"""Read the raw Asylum .ibw frames (igor2) into cache/pfm_raw_<S>.npz: height (m), amplitude, phase (deg), plus the CSV metadata order."""
import glob, re, sys, numpy as np, igor2.binarywave as bw
for s in sys.argv[1:] or ["CC", "DD", "HH"]:
    fs = [f for f in glob.glob(f"cache/pfm_raw/{s}/**/*.ibw", recursive=True) if "__MACOSX" not in f]
    fs.sort(key=lambda f: int(re.search(r"(\d+)\.ibw$", f).group(1)))
    H, A, P, D = [], [], [], []
    for f in fs:
        w = bw.load(f)["wave"]; d = w["wData"]; labs = [x.decode("latin1") for x in w["labels"][2]][1:]
        pick = lambda key: next(i for i, l in enumerate(labs) if l.startswith(key) and "Retrace" in l)
        H.append(d[:, :, pick("Height")]); A.append(d[:, :, pick("Amplitude")]); P.append(d[:, :, pick("Phase")])
        D.append(d[:, :, pick("Deflection")])
    np.savez_compressed(f"cache/pfm_raw_{s}.npz", height=np.array(H, np.float32), amp=np.array(A, np.float32), phase=np.array(P, np.float32), defl=np.array(D, np.float32))
    print(s, len(fs), "frames", np.array(H).shape, "labels", labs, "| height m %.3g..%.3g amp %.3g..%.3g phase %.1f..%.1f" % (np.min(H), np.max(H), np.min(A), np.max(A), np.min(P), np.max(P)), flush=True)

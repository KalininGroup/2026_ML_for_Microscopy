"""The real measurements: AlScN film and calibration grating, Asylum Jupiter, Tap300 levers (Liu, Slautin et al., CC BY 4.0). Units nm and degrees. Splits are fixed here.
AlScN: the three lines stored for each scan condition are identical copies: one line per condition."""
import csv, os, pathlib, pickle
import numpy as np
from twin import Lever

ROOT = pathlib.Path(os.environ.get("DTSPM", pathlib.Path(__file__).resolve().parent / "dtspm/DT-SPM_R1"))
LEVER_CURVES = Lever(21.32, 270.59e3, 470.14)             # thermal calibration stored in the header of AlScN_FD*.ibw (14 May 2026)
LEVER_SCANS = Lever(18.96, 256.50e3, 452.18)              # the same, header of Image0002.ibw (7 May 2026)
CAL_CURVES = list(range(0, 30, 3)); TEST_CURVES = [i for i in range(30) if i % 3]
CAL_RATES, TEST_RATES = (0, 1, 2), (3, 4)                 # calibration up to 1 line/s; 2 and 4 lines/s are never used to calibrate
CAL_DRIVES, TEST_DRIVES = tuple(range(0, 11, 2)), tuple(range(1, 11, 2))


def curves():
    """30 distance curves, each with its own free amplitude. Phase shifted so that the free lever reads 90; `free` is what it read before."""
    z = np.load(ROOT / "output/Tap300_AlScN.npz"); out = []
    for i in range(30):
        c = {}
        for s, e in (("", "approach"), ("2", "retract")): c[e] = dict(z=z["height" + s][i], A=z["amp" + s][i], phase=z["phase" + s][i].copy())
        a = c["approach"]; o = np.argsort(a["z"]); far = o[-200:]; c["A0"] = float(a["A"][far].mean()); p0 = c["free"] = float(a["phase"][far].mean())
        for e in ("approach", "retract"): c[e]["phase"] += 90 - p0
        out.append(c)
    return out


def scans():
    """Grid of scan lines. Keys: rate, nominal (nominal free amplitude, nm), setpoint, gain (instrument units), and the arrays height, amplitude, phase of shape
    (rate 5, drive 11, setpoint 8, gain 3, line 3, trace/retrace 2, pixel 256). Gains 100 and 150 are empty in the file and are left out."""
    z = np.load(ROOT / "data/260507-300kHz-AlScN.npz"); d = z["data"][:, :, :, :3]
    return dict(rate=z["scan_rate"], nominal=z["drives"] * 258.8 / 2.14 * 51.617, setpoint=z["setpoints"], gain=z["i_gain"][:3], height=d[..., 0:2, :] * 1e9, amplitude=d[..., 2:4, :] * 1e9, phase=d[..., 4:6, :])


# ---------------------------------------------------------------- the calibration grating: stripes 5 um apart, about 100 nm deep, 15 March 2025, another lever
LEVER_GRATING = Lever(24.485, 297.12e3, 471.23)           # header of Cali_res1_0001.ibw
DWELL = 1 / 641.03                                        # s per pixel: "Sample Rate" in the header. 25 % shorter than half a line period / 256, because the scanner also turns around; "ScanSpeed" says the same
GRATING_PIXEL = 20000 / 256                               # nm
CAL_GRATING_CURVES = [i for i in range(15) if i % 3 != 2]; TEST_GRATING_CURVES = [i for i in range(15) if i % 3 == 2]


class _Safe(pickle.Unpickler):
    """Reads only plain numpy arrays and ignores every other object, so that opening the file runs no foreign code."""
    class Ignored:
        def __init__(self, *a, **k): pass
        def __setstate__(self, s): pass

    def find_class(self, module, name):
        return super().find_class(module, name) if module.split(".")[0] == "numpy" and name in ("_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer") else self.Ignored


def grating_scans():
    """60 settings in the order of measurement. drive, setpoint (nm as set), gain (instrument units), test (the 20 held-out settings chosen by the authors of the data),
    height, amplitude, phase: (60, trace/retrace, 256), the last of the five lines recorded for each setting, as used by the authors;
    before: the line before it (metres and degrees), to see how well the microscope repeats itself."""
    with open(ROOT / "data/250315/pickles/250315_Cali1_MOBO.pickle", "rb") as f: d = _Safe(f).load()
    t, x = d["traces"][:, 4], d["x_measured"]; rows = list(csv.DictReader(open(ROOT / "splits/grating_split_manifest.csv"))); test = np.array([r["submitted_test"] == "1" for r in rows])
    assert np.allclose([float(r["drive"]) for r in rows], x[:, 0])
    return dict(drive=x[:, 0], setpoint=x[:, 1], gain=x[:, 2], test=test, height=t[:, 0:2] * 1e9, amplitude=t[:, 2:4] * 1e9, phase=t[:, 4:6], before=d["traces"][:, 3, :6])


def grating_curves():
    """15 distance curves (approach), recorded 40 minutes before the scans."""
    z = np.load(ROOT / "output/cali_fd.npz"); out = []
    for i in range(15):
        a = z["amp"][i]; p = z["phase"][i]; far = np.argsort(z["height"][i])[-10:]; out.append(dict(A0=float(a[far].mean()), drive=float(z["drive"][i]), z=z["height"][i], A=a, phase=p + 90 - p[far].mean(), free=float(p[far].mean())))
    return out

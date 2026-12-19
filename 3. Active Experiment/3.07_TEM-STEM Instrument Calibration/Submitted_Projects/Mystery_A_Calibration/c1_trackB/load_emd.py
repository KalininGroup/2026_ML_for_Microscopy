"""Read the two Velox EMD diffraction files (Track B real data) into cache/trackB/<name>.npz.

Run from the repo root: python c1_trackB/load_emd.py
Keeps the two frames separate (frame 0 = fit, frame 1 = repeatability check).
"""
import json, os, glob
import h5py, numpy as np

SRC = {"si": "c1_trackB_realdata/crystal/*.emd", "mnte": "c1_trackB_realdata/polycrystal/*.emd"}
OUT = "cache/trackB"


def read_emd(path):
    f = h5py.File(path, "r")
    g = f["Data/Image"]
    k = list(g)[0]
    md = json.loads(np.array(g[k]["Metadata"][:, 0]).tobytes().rstrip(b"\x00").decode("utf-8"))
    data = np.array(g[k]["Data"]).astype(np.float64)          # (ny, nx, frames)
    cal = float(md["BinaryResult"]["PixelSize"]["width"]) * 1e-10  # 1/m -> 1/A per px
    o = md["Optics"]
    det = [d for d in md["Detectors"].values() if d.get("DetectorName") == "BM-Ceta"][0]
    return dict(
        frames=np.moveaxis(data, -1, 0),
        k_per_px_invA=cal,
        kV=float(o["AccelerationVoltage"]) / 1e3,
        camera_length_mm=float(o["CameraLength"]) * 1e3,
        exposure_s=float(det["ExposureTime"]),
        binning=int(det["Binning"]["width"]),
        alpha_tilt_deg=float(md["Stage"]["AlphaTilt"]) * 180 / np.pi,
        beta_tilt_deg=float(md["Stage"]["BetaTilt"]) * 180 / np.pi,
        instrument=md["Instrument"]["InstrumentModel"],
        sa_aperture_um=float(o["Apertures"]["Aperture-4"]["Diameter"]) * 1e6,
    )


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, pat in SRC.items():
        p = glob.glob(pat)[0]
        d = read_emd(p)
        np.savez_compressed(f"{OUT}/{name}.npz", **{k: np.asarray(v) for k, v in d.items()})
        fr = d["frames"]
        print(name, os.path.basename(p), fr.shape, f"{d['kV']:.0f} kV", f"L {d['camera_length_mm']:.0f} mm",
              f"{d['k_per_px_invA']:.6f} 1/A/px", f"exp {d['exposure_s']*1e3:.1f} ms",
              f"tilt a {d['alpha_tilt_deg']:.2f} b {d['beta_tilt_deg']:.2f} deg",
              "max", fr.max(axis=(1, 2)), "frame diff rms/mean", round(float(np.std(fr[0] - fr[1]) / fr.mean()), 3))

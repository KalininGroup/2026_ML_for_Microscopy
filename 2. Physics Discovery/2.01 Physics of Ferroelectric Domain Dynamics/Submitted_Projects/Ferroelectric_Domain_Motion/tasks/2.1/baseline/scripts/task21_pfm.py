"""2.1 baseline on the organiser GIF renders (raw .ibw zips not reachable: Zenodo DOI unregistered).
Crops the PFM phase panel, inverts the twilight_shifted colormap (-90..270 deg), thresholds,
tracks switched area and domain-wall displacement per frame."""
import sys, time, numpy as np, pandas as pd
from PIL import Image
from matplotlib import colormaps
from scipy import ndimage as ndi
t0 = time.time()
D = sys.argv[1]; META = sys.argv[2]
meta = pd.read_csv(META)
cm = (colormaps["twilight_shifted"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)
phase_of = np.linspace(-90, 270, 256)
X0, X1, Y0, Y1 = 771, 1017, 78, 323          # phase panel interior in the 1100x540 render
for tag in ["CC", "DD", "HH"]:
    im = Image.open(f"{D}/PZT_{tag}_series.gif")
    m = meta[meta.series == tag].reset_index(drop=True)
    scan_um = float(m.ScanSize.iloc[0]) * 1e6
    frames = []
    for k in range(im.n_frames):
        im.seek(k)
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)[Y0:Y1, X0:X1]
        d = ((rgb[:, :, None, :] - cm[None, None]) ** 2).sum(-1)
        frames.append(phase_of[d.argmin(-1)])
    ph = np.stack(frames)                      # (T, H, W) approx phase in deg
    T, H, W = ph.shape
    px_nm = scan_um * 1e3 / W
    lo, hi = np.percentile(ph, [5, 95]); thr = 0.5 * (lo + hi)   # same rule as starter cell 25
    mask = np.stack([ndi.median_filter((f > thr).astype(np.uint8), size=5) for f in ph]).astype(bool)
    frac = mask.mean(axis=(1, 2))
    area_um2 = frac * scan_um ** 2
    # wall length = number of unlike neighbour pixel edges * pixel size
    wall_px = (mask[:, 1:, :] != mask[:, :-1, :]).sum(axis=(1, 2)) + (mask[:, :, 1:] != mask[:, :, :-1]).sum(axis=(1, 2))
    wall_um = wall_px * px_nm * 1e-3
    dA = np.diff(area_um2)                                   # um^2 per frame
    L = 0.5 * (wall_um[1:] + wall_um[:-1])
    valid = L > 0.5                                          # need a wall at least 0.5 um long
    disp_nm = np.abs(dA[valid]) / L[valid] * 1e3             # mean normal wall displacement per frame
    dt = np.diff(m.t_meas_s.values[:T])[valid]
    v = disp_nm / dt                                         # nm/s
    V = m.TipVoltage.values[:T].astype(float)
    # coercive bias estimate: bias where switched fraction crosses 0.5 (first crossing each direction)
    cross = [(V[i] + V[i + 1]) / 2 for i in range(T - 1) if (frac[i] - 0.5) * (frac[i + 1] - 0.5) < 0]
    print(f"\n=== series {tag}: gif frames={T} (metadata rows={len(m)}), panel crop={W}x{H}px, scan={scan_um:.0f} um, px={px_nm:.1f} nm, bias {V.min():+.1f}..{V.max():+.1f} V")
    print(f"phase 5/95 pct = {lo:.0f}/{hi:.0f} deg, threshold = {thr:.0f} deg")
    print(f"switched fraction: min={frac.min():.3f} max={frac.max():.3f} first={frac[0]:.3f} last={frac[-1]:.3f}")
    print(f"switched area (um^2): min={area_um2.min():.2f} max={area_um2.max():.2f}")
    print(f"max |dA| per frame = {np.abs(dA).max():.2f} um^2 at frame {int(np.abs(dA).argmax())+1} (bias {V[int(np.abs(dA).argmax())+1]:+.1f} V)")
    print(f"wall length (um): median={np.median(wall_um):.1f} max={wall_um.max():.1f}")
    print(f"frames with a wall (>0.5 um): {int(valid.sum())}/{T-1}")
    if valid.sum():
        print(f"wall displacement per frame (nm): mean={disp_nm.mean():.1f} median={np.median(disp_nm):.1f} p90={np.percentile(disp_nm,90):.1f} max={disp_nm.max():.1f}")
        print(f"wall velocity (nm/s): mean={v.mean():.3f} median={np.median(v):.3f} p90={np.percentile(v,90):.3f} max={v.max():.3f}")
    print(f"bias at 50% switched crossings (V): {[round(c,2) for c in cross]}")
    np.save(f"{D}/phase_{tag}.npy", ph.astype(np.float32))
print(f"\nwall time {time.time()-t0:.1f} s")

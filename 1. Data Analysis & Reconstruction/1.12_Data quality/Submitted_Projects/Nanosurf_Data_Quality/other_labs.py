"""Test on open data from other labs and microscopes. Nothing was tuned on them. Writes results/other_labs.json.
  A  31 scans with both passes: RNA structures on mica, JPK microscope (Verstraeten and Goepfrich 2025, doi 10.5281/zenodo.17180007, files *.jpk)
       ranking of all scans by each score; then six kinds of known damage added to every scan: does the score fall, as it should?
  B  7 scans damaged by a loud tone, made on purpose on gold (Zielinski, doi 10.34808/ybw9-ka26, set12.mdt), and 2 calm scans of sapphire (doi 10.34808/d72n-hv87, Set10.mdt)
       one pass only, so only the artifact part of Clean can be tested
  C  10 worn or broken tips and a new one, on a sample of tall spikes (Zielinski, doi 10.34808/eyjz-2153, Set11.mdt)
       one pass only, so only Sharpness can be tested, with the pixel bands used on silicon
Usage: python other_labs.py <folder with the .jpk files> <folder with the .mdt files>"""
import sys, glob, json, os, struct, warnings, multiprocessing as mp, numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import lfilter
import afmq, metrics, onepass

def read_jpk(path):
    """Both height passes (nm) and the scan size (nm) of a JPK image file."""
    import tifffile
    out = {}
    with tifffile.TiffFile(path) as t:
        size = float(t.pages[0].tags[0x8042].value) * 1e9
        for p in t.pages[1:]:
            v = lambda k: p.tags[k].value if k in p.tags else None
            if v(0x8052) == "Height": out["retrace" if "retrace : true" in str(v(0x8053)) else "trace"] = (p.asarray().astype(float) * float(v(0x8134)) + float(v(0x8135))) * 1e9
    return out["trace"], out["retrace"], size

def read_mdt(path):
    """Height images of an NT-MDT file: list of (frame number, image in nm, pixel size in nm)."""
    b = open(path, "rb").read(); n = struct.unpack_from("<H", b, 12)[0] + 1; o = 33; out = []
    for i in range(n):
        size, kind = struct.unpack_from("<IH", b, o); var = struct.unpack_from("<H", b, o + 20)[0]
        if kind == 0:
            px, dz = struct.unpack_from("<f", b, o + 26)[0] / 10, struct.unpack_from("<f", b, o + 46)[0]; q = o + 22 + var; nx, ny = struct.unpack_from("<2H", b, q + 2); q += 8; e = q + 2 * nx * ny; L = struct.unpack_from("<I", b, e)[0]
            if b[e + 4:e + 4 + L] == b"Height": out.append((i + 1, np.frombuffer(b, "<i2", nx * ny, q).reshape(ny, nx) * float(dz), px))
        o += size
    return out

def scores(a, b, size):
    r = afmq.score(a, b, size); p = metrics.panel(a, b, size); A, B = metrics.align(afmq.flatten(a), afmq.flatten(b))
    return {"Q (ours)": r["Q"], "Match": r["corr"], "Detail": r["real"], "Clean": r["clean"] * r["guard"], "SSIM": p["SSIM"], "PSNR": p["PSNR"], "Ring correlation": p["Ring correlation (FRC)"], "Plain correlation": r["corr"],
            "Pass difference": -float(np.abs(A - B).mean() / A.std()), "One-pass model": onepass.score(a, size)["fidelity"]}

def damage(a, b):
    """Six changes that always make a scan worse. Sizes are relative to the height spread s of the scan itself."""
    a, b = afmq.flatten(a), afmq.flatten(b); s = a.std(); r = np.random.default_rng(0); ny, nx = a.shape; y, x = np.mgrid[:ny, :nx]; w = .2 * s * np.sin(2 * np.pi * (x / 18 + y / 300)); F, B = a.copy(), b.copy()
    for i in np.where(r.random(ny) < .1)[0]: q = r.normal(0, 1.5 * s, nx // 50 + 1).repeat(50)[:nx]; F[i] += q; B[i] += q
    k = np.exp(-1 / 8); lag = lambda z: lfilter([1 - k], [1, -k], z, axis=1, zi=k * z[:, :1])[0]
    return {"more noise": (a + r.normal(0, .5 * s, a.shape), b + r.normal(0, .5 * s, b.shape)), "stripes": (a + w, b + w), "broken lines": (F, B), "smoothed": (gaussian_filter(a, 2), gaussian_filter(b, 2)),
            "smoothed along lines": (gaussian_filter1d(a, 2, axis=1), gaussian_filter1d(b, 2, axis=1)), "slow feedback": (lag(a), lag(b[:, ::-1])[:, ::-1])}

def one(f):
    warnings.filterwarnings("ignore"); a, b, size = read_jpk(f); return dict(name=os.path.basename(f)[:-4], size=size, untouched=scores(a, b, size), damaged={k: scores(*v, size) for k, v in damage(a, b).items()}, warnings=afmq.score(a, b, size)["warnings"])

if __name__ == "__main__":
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", 6))) as p: A = p.map(one, sorted(glob.glob(sys.argv[1] + "/*.jpk")), 1)
    out = dict(scans=A, fooled={}, kinds=list(A[0]["damaged"])); print(len(A), "scans")
    for m in A[0]["untouched"]:
        if m in ("Detail", "Clean", "Match"): continue
        v = {k: sum(r["damaged"][k][m] >= r["untouched"][m] - .02 * abs(r["untouched"][m]) for r in A) for k in out["kinds"]}; out["fooled"][m] = v; o = sorted(A, key=lambda r: -r["untouched"][m]); print(m.ljust(18), "fooled", sum(v.values()), "of", len(A) * len(v), v, "| rank of the ruined scan (Filament_19):", [r["name"] for r in o].index("Filament_19") + 1)
    M = sys.argv[2]; clean = lambda z: (lambda t: float(np.prod([1 - x for x in afmq.artifacts(t, t, afmq.spectra(t, t, 2. * t.shape[1])).values()])))(afmq.flatten(z))
    out["tone"] = [clean(z) for _, z, _ in read_mdt(M + "/set12.mdt")]; out["calm"] = [clean(z) for _, z, _ in read_mdt(M + "/Set10.mdt")]; print("Clean, loud tone", np.round(out["tone"], 2), "| calm", np.round(out["calm"], 2))
    T = []
    for i, z, px in read_mdt(M + "/Set11.mdt"):
        r = afmq.score(z, z, 2. * z.shape[1]); T.append(dict(frame=i, lines=len(z), along=r["tip_x"], across=r["tip_y"]))
    new = next(t for t in T if t["frame"] == 15); out["tips"] = T; print("Sharpness against the new tip (dB, along / across):", {t["frame"]: (round(t["along"] - new["along"], 1), round(t["across"] - new["across"], 1)) for t in T})
    json.dump(out, open("results/other_labs.json", "w"))

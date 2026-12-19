"""load a series of Asylum .ibw -> signed response (trace, retrace), height, metadata. usage: load_ibw.py DIR TAG"""

import sys, glob, re, numpy as np, pandas as pd
from igor2 import binarywave as bw
from scipy.ndimage import gaussian_filter as gf, shift as sh
from skimage.registration import phase_cross_correlation as pcc

MISSING = set()  # channels absent from the file, filled with the opposite scan direction


def load(d):
    fs = [f for f in glob.glob(d + "/**/*.ibw", recursive=True) if "__MACOSX" not in f]
    fs.sort(key=lambda f: int(re.search(r"(\d+)\.ibw$", f)[1]))
    D = {k: [] for k in ("H", "At", "Ar", "Pt", "Pr")}
    M = []
    for f in fs:
        w = bw.load(f)["wave"]
        a = w["wData"]
        L = [x.decode("latin1") for x in w["labels"][2] if x]

        def g(s):
            i = next((i for i, l in enumerate(L) if l.startswith(s)), None)
            if i is None:
                i = next(
                    i
                    for i, l in enumerate(L)
                    if l.startswith(
                        s.replace("Trace", "Retrace") if "Retrace" not in s else s.replace("Retrace", "Trace")
                    )
                )
                MISSING.add(s)
            return a[:, :, i].T.astype(np.float32)

        for k, s in (
            ("H", "HeightRetrace"),
            ("At", "AmplitudeTrace"),
            ("Ar", "AmplitudeRetrace"),
            ("Pt", "PhaseTrace"),
            ("Pr", "PhaseRetrace"),
        ):
            D[k].append(g(s))
        n = {}
        for l in w["note"].decode("latin1").replace("\r", "\n").split("\n"):
            if ":" in l:
                q, v = l.split(":", 1)
                n.setdefault(q.strip(), v.strip())
        n["frame"] = int(re.search(r"(\d+)\.ibw$", f)[1])
        M.append(n)
    return {k: np.stack(v) for k, v in D.items()}, pd.DataFrame(M)


def signed(A, P, ax=None):
    if ax is None:
        ax = np.angle((A * np.exp(2j * np.deg2rad(P))).mean()) / 2
    return A * np.cos(np.deg2rad(P) - ax), A * np.sin(np.deg2rad(P) - ax), ax


def drift(H):
    S = [np.zeros(2)]
    h = [gf(x, 1) - gf(x, 20) for x in H]
    for i in range(1, len(H)):
        S.append(S[-1] + pcc(h[i - 1], h[i], upsample_factor=10)[0])
    return np.array(S)


if __name__ == "__main__":
    D, M = load(sys.argv[1])
    t = sys.argv[2]
    Xr, Qr, ax = signed(D["Ar"], D["Pr"])
    Xt, Qt, axt = signed(D["At"], D["Pt"])
    if np.mean(Xr * Xt) < 0:
        Xt = -Xt
    S = drift(D["H"])
    al = lambda Z: np.stack([sh(z, s, order=1, mode="nearest") for z, s in zip(Z, S)]).astype(np.float32)
    print("missing channels:", MISSING or "none")
    print(
        D["H"].shape,
        "axis",
        np.rad2deg([ax, axt]).round(1),
        "quad/inphase",
        (Qr.std() / Xr.std()).round(3),
        "drift max px",
        np.abs(S).max(0),
        "trace/retrace corr",
        np.corrcoef(Xr.ravel()[::7], Xt.ravel()[::7])[0, 1].round(3),
    )
    V = M.TipVoltage.astype(float).values
    sec = M.Seconds.astype(float).values
    np.savez(f"{t}_raw.npz", X=al(Xr), Xt=al(Xt), H=al(D["H"]), V=V, t=sec - sec[0])
    M.to_pickle(f"{t}_meta.pkl")
    print("metadata fields that vary:", [c for c in M if M[c].nunique(dropna=False) > 1])

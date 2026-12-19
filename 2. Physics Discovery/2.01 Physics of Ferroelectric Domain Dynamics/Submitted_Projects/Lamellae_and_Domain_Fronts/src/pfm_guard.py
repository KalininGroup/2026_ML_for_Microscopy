"""PFM Guard: check a recorded PFM image series for changes that are not domain motion.
usage: python pfm_guard.py FOLDER_WITH_IBW OUTPUT_PREFIX
writes PREFIX_report.csv, PREFIX_report.png and PREFIX_corrected.npz
Thresholds are hand-set (see constants) and only checked on three series plus injected faults."""

import sys, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter as gf

INV = 0.5  # sign inversion: |X2+X1| below INV*|X2-X1|
UNI = 0.5  # background: more than this share of the change is uniform ...
SHIFT = 0.10  # ... and the uniform shift exceeds this share of the typical response
KEYS = [
    "PhaseOffset",
    "DriveAmplitude",
    "DriveFrequency",
    "ScanSize",
    "ScanAngle",
    "ScanRate",
    "ScanPoints",
    "ScanLines",
    "XOffset",
    "YOffset",
    "InvOLS",
    "SurfaceVoltage",
]


def check(X, V=None, meta=None):
    F = np.stack([gf(x, 1)[4:-4, 4:-4] for x in X]).reshape(len(X), -1).astype(np.float64)
    typ = np.median(abs(F))
    rows = []
    sg = 1
    signs = [1]
    for i in range(len(F) - 1):
        a, b = F[i], F[i + 1]
        d = b - a
        inv = ((b + a) ** 2).mean() ** 0.5 < INV * (d**2).mean() ** 0.5
        e = (-b - a) if inv else d
        u = e.mean() ** 2 / (e**2).mean()
        bg = u > UNI and abs(e.mean()) > SHIFT * typ
        why = []
        po = 0
        if meta is not None:
            for k in KEYS:
                if k in meta and str(meta[k].iloc[i]) != str(meta[k].iloc[i + 1]):
                    why.append(f"setting {k}: {meta[k].iloc[i]} -> {meta[k].iloc[i+1]}")
            if "PhaseOffset" in meta:
                po = abs((float(meta.PhaseOffset.iloc[i + 1]) - float(meta.PhaseOffset.iloc[i]) + 180) % 360 - 180)
        if inv:
            sg = -sg
            why.append(
                "whole image changes sign"
                + (" (explained by phase offset)" if abs(po - 180) < 20 else " (no setting change recorded)")
            )
        if bg:
            why.append(f"uniform background, {100*u:.0f}% of the change")
        signs.append(sg)
        rows.append(
            dict(
                frame=i + 1,
                bias_V=None if V is None else V[i + 1],
                uniform_share=round(u, 3),
                inversion=bool(inv),
                background=bool(bg),
                setting_change=any("setting" in w for w in why),
                reason="; ".join(why),
            )
        )
    return pd.DataFrame(rows), np.array(signs)


def main(folder, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from load_ibw import load, signed

    D, M = load(folder)
    X, _, _ = signed(D["Ar"], D["Pr"])
    V = M.TipVoltage.astype(float).values
    R, s = check(X, V, M)
    R.to_csv(out + "_report.csv", index=False)
    np.savez_compressed(
        out + "_corrected.npz", signed_response=(X * s[:, None, None]).astype(np.float32), sign=s, bias_V=V
    )
    n = len(R)
    print(
        f"{out}: {n} changes | inversions {R.frame[R.inversion].tolist()} | uniform background {int(R.background.sum())} | setting changes {R.frame[R.setting_change].tolist()}"
    )
    [print("   frame", r.frame, r.reason) for r in R[R.inversion | R.setting_change].itertuples()]
    f, a = plt.subplots(2, 1, figsize=(12, 5), sharex=True, constrained_layout=True, height_ratios=[2, 1])
    c = np.where(R.inversion, "#d1495b", np.where(R.background, "#eda100", "#b9b7af"))
    a[0].bar(R.frame, R.uniform_share, color=c, width=0.9)
    a[0].set(
        ylim=(0, 1.05),
        ylabel="uniform share of change",
        title=f"{out}: grey = no flag, amber = uniform background, red = sign inversion",
    )
    for k in R.frame[R.inversion]:
        a[0].annotate("sign inversion", (k, 0.3), ha="center", color="#d1495b")
    a[1].plot(range(len(V)), V, c="#333")
    a[1].set(ylabel="bias (V)", xlabel="frame")
    [x.spines[["top", "right"]].set_visible(False) for x in a]
    f.savefig(out + "_report.png", dpi=90)
    return R


def cli():
    if len(sys.argv) != 3:
        sys.exit("usage: pfm-guard FOLDER_WITH_IBW OUTPUT_PREFIX")
    main(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    cli()

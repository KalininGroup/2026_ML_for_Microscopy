"""Synthetic image v2: the v1 membrane plus lung-like context and the distractors
that the v3 audit showed the detector falls for.

SANITY CHECK ONLY: this image is built to contain the context features we invented,
so a good score on it shows the code computes what we think, NOT that the features work.

Identical to synth_image.py: membrane curve shape and length, SEPARATION 60->200 nm,
line width/depth/blur, 6 gaps, the 130-nm side line, 3 rings, 15 blobs, correlated
texture (SD 6, 20 nm), pixel noise 6.05 (5.51 nm), 2x2 supersampling, 8-bit.
Changed (needed for the new content):
  - field 16 x 16 um (v1: 6 x 6) so that 4-7 um cells fit; the membrane is shifted by
    (+5000, +2000) nm; rings and blobs are spread over the whole field.
  - rendered at 5.51 nm only (the detection scale); not at 3.38 nm.
Added, near the true membrane:
  - AIRSPACE on the d < 0 side: grey 205, texture x0.15, up to 3 um from the line.
  - CAPILLARY on the d > 0 side: grey 118, extra texture SD 10 (40 nm), up to 2.5 um,
    with 4 dark smooth ellipses (red cells, grey 70, 1.2-2 um) >= 400 nm from the line.
Added, away from the membrane (neutral tissue, grey 142):
  - 3 large dark uniform ellipses 6x4, 5x4, 7x5 um, grey 70, sharp edge, texture x0.3
    (the 'cell edge' false alarms of the audit).
  - 8 straight dark line pairs, 1.5 um long, separation 90-180 nm, no context
    (the 'plain texture line' false alarms of the audit).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import synth_image as s1
from synth_image import A_LINE, SIG_L, GAP_FRAC, GAP_LEN, D1_FRAC, D1_OFF, TEXT_SD, TEXT_CORR, S_of, smoothstep_on
from profile_check import OUT

FIELD = 16000.0
SHIFT = np.array([5000.0, 2000.0])
PX = 5.51
NOISE = 6.05
AIR_LEVEL, AIR_TEX, AIR_DEPTH = 205.0, 0.15, 3000.0
CAP_LEVEL, CAP_TEX_SD, CAP_DEPTH = 118.0, 10.0, 2500.0
RBC_LEVEL, RBC_TEX = 70.0, 0.3
NEUTRAL = 142.0
rng = np.random.default_rng(11)


def build():
    x = np.arange(-100, 6100.5, 0.5)
    y = 3000 + 900 * np.sin(2 * np.pi * x / 7000) + 120 * np.sin(2 * np.pi * x / 2300)
    C = np.c_[x, y] + SHIFT
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]
    T = np.gradient(C, axis=0); T /= np.hypot(*T.T)[:, None]
    N = np.c_[-T[:, 1], T[:, 0]]
    L = s[-1]
    gaps = [(f * L - g / 2, f * L + g / 2) for f, g in zip(GAP_FRAC, GAP_LEN)]
    tree = cKDTree(C)
    # big dark cells away from the membrane
    rbc_big = [(3200, 12000, 3000, 2000, 0.3), (9000, 13300, 2500, 2000, -0.2),
               (13300, 10500, 3500, 2500, 1.2)]
    # red cells inside the capillary (d > 0 side), >= 400 nm from the line
    rbc_cap = []
    while len(rbc_cap) < 4:
        k = rng.integers(len(C) // 8, 7 * len(C) // 8)
        off = rng.uniform(900, 1800)
        c = C[k] + N[k] * off
        a, b = rng.uniform(600, 1000), rng.uniform(400, 600)
        if off - a > 400 and all(np.hypot(*(c - q[:2])) > 1500 for q in rbc_cap):
            rbc_cap.append((c[0], c[1], a, b, float(np.arctan2(N[k, 1], N[k, 0]) + np.pi / 2)))
    # straight line pairs in neutral tissue
    def neutral(p, margin):
        if tree.query(p)[0] < 3500:
            return False
        for cx, cy, a, b, th in rbc_big:
            if ellipse_r(p[None, :], cx, cy, a, b, th)[0] < 1 + margin / min(a, b):
                return False
        return 800 < p[0] < FIELD - 800 and 800 < p[1] < FIELD - 800
    pairs = []
    while len(pairs) < 8:
        p = rng.uniform(0, FIELD, 2)
        if neutral(p, 900) and all(np.hypot(*(p - q[:2])) > 1600 for q in pairs):
            pairs.append((p[0], p[1], rng.uniform(0, np.pi), rng.uniform(90, 180)))
    rings, blobs = [], []
    while len(rings) < 3:
        c = rng.uniform(500, FIELD - 500, 2)
        if tree.query(c)[0] > 450:
            rings.append((c[0], c[1], rng.uniform(60, 100)))
    for _ in range(15):
        c = rng.uniform(0, FIELD, 2)
        blobs.append((c[0], c[1], rng.uniform(20, 60), rng.uniform(30, 60), float(tree.query(c)[0])))
    return dict(C=C, s=s, N=N, L=L, gaps=gaps, tree=tree, d1=(D1_FRAC[0] * L, D1_FRAC[1] * L),
                rbc_big=rbc_big, rbc_cap=rbc_cap, pairs=pairs, rings=rings, blobs=blobs)


def ellipse_r(P, cx, cy, a, b, th):
    dx, dy = P[:, 0] - cx, P[:, 1] - cy
    u = dx * np.cos(th) + dy * np.sin(th); v = -dx * np.sin(th) + dy * np.cos(th)
    return np.hypot(u / a, v / b)          # < 1 inside


def model(t, P):
    """Returns noiseless grey value and the texture multiplier, and extra-texture weight."""
    dist, k = t["tree"].query(P)
    d = np.einsum("ij,ij->i", P - t["C"][k], t["N"][k])
    s = t["s"][k]
    S = S_of(s, t["L"])
    span = (k > 0) & (k < len(t["C"]) - 1)
    sm = lambda z, w: np.clip(z / w + 0.5, 0, 1)
    near = sm(1500 - dist, 300)
    v = NEUTRAL + 12 * np.tanh(-d / 40) * near
    tm = np.ones(len(P))
    wa = span * sm(-d - (S / 2 + 60), 30) * sm(AIR_DEPTH - dist, 200)
    wc = span * sm(d - (S / 2 + 60), 30) * sm(CAP_DEPTH - dist, 200)
    v = v * (1 - wa - wc) + AIR_LEVEL * wa + CAP_LEVEL * wc
    tm = tm * (1 - wa) + AIR_TEX * wa
    for cx, cy, a, b, th in t["rbc_cap"] + t["rbc_big"]:
        w = sm(1 - ellipse_r(P, cx, cy, a, b, th), 10 / min(a, b))
        v = v * (1 - w) + RBC_LEVEL * w
        tm = tm * (1 - w) + RBC_TEX * w
    amp = np.ones_like(s)
    for a, b in t["gaps"]:
        amp -= smoothstep_on(s, a, b)
    amp = np.clip(amp, 0, 1) * A_LINE * span
    G = lambda u, sg: np.exp(-u ** 2 / (2 * sg ** 2))
    v -= amp * (G(d + S / 2, SIG_L) + G(d - S / 2, SIG_L))
    v -= A_LINE * smoothstep_on(s, *t["d1"], w=40) * G(d - D1_OFF, SIG_L) * span
    for cx, cy, th, sp in t["pairs"]:
        dx, dy = P[:, 0] - cx, P[:, 1] - cy
        along = dx * np.cos(th) + dy * np.sin(th); across = -dx * np.sin(th) + dy * np.cos(th)
        on = np.clip((750 - np.abs(along)) / 40 + 0.5, 0, 1)
        v -= A_LINE * on * (G(across + sp / 2, SIG_L) + G(across - sp / 2, SIG_L))
    for cx, cy, r in t["rings"]:
        v -= A_LINE * G(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r, SIG_L)
    for cx, cy, sg, a, _ in t["blobs"]:
        v -= a * G(np.hypot(P[:, 0] - cx, P[:, 1] - cy), sg)
    return v, tm, wc


def render(t):
    n = int(round(FIELD / PX))
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    img = np.zeros(n * n); tmul = np.zeros(n * n); wcap = np.zeros(n * n)
    for oy, ox in ((-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25)):
        P = np.c_[(jj.ravel() + 0.5 + ox) * PX, (ii.ravel() + 0.5 + oy) * PX]
        for k in range(0, len(P), 2_000_000):
            v, tm, wc = model(t, P[k:k + 2_000_000])
            img[k:k + 2_000_000] += v / 4; tmul[k:k + 2_000_000] += tm / 4; wcap[k:k + 2_000_000] += wc / 4
    img, tmul, wcap = (a.reshape(n, n) for a in (img, tmul, wcap))
    tex = ndi.gaussian_filter(rng.normal(0, 1, (n, n)), TEXT_CORR / PX)
    img += tex / tex.std() * TEXT_SD * tmul
    tex2 = ndi.gaussian_filter(rng.normal(0, 1, (n, n)), 40 / PX)
    img += tex2 / tex2.std() * CAP_TEX_SD * wcap
    img += rng.normal(0, NOISE, (n, n))
    return np.clip(np.round(img), 0, 255)


def main():
    t = build()
    img = render(t)
    np.save(OUT / "synth_image_v2_5.51.npy", img.astype(np.uint8))
    np.savez(OUT / "synth_image_v2_truth.npz", centre_xy_nm=t["C"], s_nm=t["s"],
             separation_nm=S_of(t["s"], t["L"]), gaps_s_nm=np.array(t["gaps"]),
             d1_s_nm=np.array(t["d1"]), rings=np.array(t["rings"]), blobs=np.array(t["blobs"]),
             field_nm=FIELD, px_nm=PX, rbc_big=np.array(t["rbc_big"]), rbc_cap=np.array(t["rbc_cap"]),
             line_pairs=np.array(t["pairs"]))
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=[0, FIELD / 1000, FIELD / 1000, 0])
    ax.plot(t["C"][:, 0] / 1000, t["C"][:, 1] / 1000, color="#f47230", lw=0.8, alpha=0.7,
            label="true membrane centre line")
    for cx, cy, th, sp in t["pairs"]:
        e = np.array([np.cos(th), np.sin(th)]) * 750
        ax.plot([(cx - e[0]) / 1000, (cx + e[0]) / 1000], [(cy - e[1]) / 1000, (cy + e[1]) / 1000],
                color="#257de0", lw=0.8)
    ax.plot([], [], color="#257de0", label="distractor line pairs (no context)")
    ax.set_xlabel("x, µm"); ax.set_ylabel("y, µm")
    ax.set_title("Synthetic image v2 (5.51 nm/px): membrane between airspace (top) and capillary,\n"
                 "plus 3 large dark cells and 8 line pairs away from it")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "synth_image_v2.png", dpi=110); plt.close(fig)
    print(f"image {img.shape}, mean {img.mean():.1f}; membrane length {t['L']:.0f} nm; "
          f"rbc in capillary {len(t['rbc_cap'])}, line pairs {len(t['pairs'])}")


if __name__ == "__main__":
    main()

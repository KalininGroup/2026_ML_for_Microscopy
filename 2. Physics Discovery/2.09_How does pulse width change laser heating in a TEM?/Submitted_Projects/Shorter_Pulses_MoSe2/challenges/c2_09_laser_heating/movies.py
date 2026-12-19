"""The two published movies: one labelled region each at 9.2 mW, and the power at which the film starts to change.

python movies.py FOLDER      FOLDER keeps the downloads (2 movies, 48 MB, CC BY-NC 4.0, and the frame map of the starter package)
"""
import csv, json, pathlib, sys, urllib.request
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks

HERE = pathlib.Path(__file__).parent
URL = {"S1": "https://ndownloader.figshare.com/files/27830016", "S2": "https://ndownloader.figshare.com/files/27830019"}
PX_PER_NM = {"S1": 168 / 5, "S2": 169 / 10}             # length of the scale bar in the frames
FRAME = {"S1": 76, "S2": 80}                            # both at 9.2 mW
REGION = {"S1": (480, 194, 72), "S2": (536, 98, 64)}    # x, y, side in pixels
BAND = {"S1": (0.55, 0.95), "S2": (0.22, 0.32)}         # nm, where the fringe period is searched


def frames(path):
    c, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, x = c.read()
        if not ok:
            return np.array(out)
        out.append(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(float))


def fringes(img, movie):
    """Period (nm) and direction of the strongest fringes in the marked region."""
    x, y, s = REGION[movie]
    p = img[y:y + s, x:x + s]
    p = (p - p.mean()) * np.outer(np.hanning(s), np.hanning(s))
    k = np.fft.fftfreq(1024) * PX_PER_NM[movie]
    kx, ky = np.meshgrid(k, k)
    kr = np.hypot(kx, ky)
    S = np.abs(np.fft.fft2(p, (1024, 1024))) * ((kr > 1 / BAND[movie][1]) & (kr < 1 / BAND[movie][0]))
    i = S.argmax()
    return 1 / kr.flat[i], np.array([kx.flat[i], ky.flat[i]]) / kr.flat[i]


def profile(img, movie, u, half_nm, width=7):
    x, y, s = REGION[movie]
    d = np.linspace(-half_nm, half_nm, 400)
    c, v = np.array([x + s / 2, y + s / 2]), np.array([-u[1], u[0]])
    pts = [c[:, None] + u[:, None] * d * PX_PER_NM[movie] + (v * o)[:, None] for o in np.arange(width) - width // 2]
    return d, np.mean([map_coordinates(img, [q[1], q[0]], order=1) for q in pts], 0), pts[width // 2]


def ring_power(x, ppn, lo, hi, n=520):
    k = np.fft.fftfreq(n) * ppn
    kr = np.hypot(*np.meshgrid(k, k))
    x = x[80:80 + n, :n]
    S = np.abs(np.fft.fft2((x - x.mean()) / x.std() * np.outer(np.hanning(n), np.hanning(n))))**2
    return S[(kr > 1 / hi) & (kr < 1 / lo)].mean() / S[(kr > 1 / 3) & (kr < 1 / 0.2)].mean()


def speckle(F, ppn, n=520):
    """Strength of the 0.6-0.8 nm grain of the amorphous film, relative to the whole spectrum (median in the ring)."""
    w = np.outer(np.hanning(n), np.hanning(n))
    k = np.fft.fftfreq(n) * ppn
    kr = np.hypot(*np.meshgrid(k, k))
    ring, ref = (kr > 1 / 0.8) & (kr < 1 / 0.6), (kr > 1 / 3) & (kr < 1 / 0.2)
    out = []
    for x in F[:, 80:80 + n, :n]:                       # leaves out the power label and the scale bar
        S = np.abs(np.fft.fft2((x - x.mean()) / x.std() * w))**2
        out.append(np.median(S[ring]) / np.median(S[ref]))
    return np.array(out)


def main(folder):
    folder = pathlib.Path(folder)
    rows = list(csv.DictReader(open(folder / "movie-frame-pulse-map.csv")))
    fig, ax = plt.subplots(2, 3, figsize=(12, 7.6), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    res = {}
    for j, (m, name) in enumerate((("S1", "graphene"), ("S2", "MoSe$_2$"))):
        f = folder / f"{m}.mp4"
        if not f.exists():
            urllib.request.urlretrieve(URL[m], f)
        F = frames(f)
        P = np.array([float(r["power_label_mW"]) for r in rows if r["movie_id"] == m])
        assert len(P) == len(F)
        img = F[FRAME[m]]
        d, u = fringes(img, m)
        pos, prof, line = profile(img, m, u, 1.0)
        peaks = pos[find_peaks(-prof if m == "S1" else prof, prominence=0.25 * np.ptp(prof))[0]]
        a, (x, y, s) = ax[j, 0], REGION[m]
        a.imshow(img, cmap="gray"); a.set_xticks([]); a.set_yticks([])
        a.add_patch(plt.Rectangle((x, y), s, s, ec="#ffb000", fc="none", lw=2))
        a.set_title(f"WSe$_x$ on {name}, 10 ms pulses, 9.2 mW (frame {FRAME[m]})", fontsize=10)
        b = ax[j, 1]
        g = 20
        b.imshow(img[y - g:y + s + g, x - g:x + s + g], cmap="gray", extent=(x - g, x + s + g, y + s + g, y - g), interpolation="bicubic")
        b.plot(line[0], line[1], color="#ffb000", lw=1.5); b.set_xticks([]); b.set_yticks([])
        b.set_title(("layers standing on edge" if m == "S1" else "crystal planes of a flat layer") + f", {d:.2f} nm", fontsize=10)
        # strength of the same fringes over the whole frame, at 9.2 mW relative to the powers up to 2.6 mW
        near = [ring_power(x, PX_PER_NM[m], d * .97, d * 1.03) for x in F]
        gain = float(np.mean([n for n, p in zip(near, P) if p == 9.2]) / np.mean([n for n, p in zip(near, P) if p < 3]))
        sp = speckle(F, PX_PER_NM[m])
        lev = np.unique(P)
        val = np.array([np.median(sp[P == p]) for p in lev])
        top, bot = np.median(val[lev <= 5]), np.median(val[(lev >= 10) & (lev <= 13)])
        rel = (val - bot) / (top - bot)
        cross = lambda q: float(next(np.interp(-q, -rel[i:i + 2], lev[i:i + 2]) for i in range(len(lev) - 1) if rel[i] >= q > rel[i + 1] and np.all(rel[i + 1:] < q + .15)))
        res[m] = dict(period_nm=d, lattice_fringes_vs_start=gain, peak_positions_nm=peaks.tolist(), power_80=cross(.8), power_50=cross(.5), power_20=cross(.2))
        c = ax[j, 2]
        c.plot(P, (sp - bot) / (top - bot), ".", color="#9aa4b1", ms=4, label="single frames")
        c.plot(lev, rel, "-", color="#2a6fbb", lw=2, label="median per power")
        c.axvline(9.2, color="#333", lw=1, ls=":"); c.text(9.35, 1.12, "9.2 mW", fontsize=9)
        c.set(xlim=(0, 17), ylim=(-.25, 1.45), xlabel="laser power, 10 ms pulses (mW)", ylabel="amorphous grain left (relative)")
        c.set_title(f"half of the change at {res[m]['power_50']:.1f} mW", fontsize=10); c.legend(fontsize=8, frameon=False, loc="lower left")
        c.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.005, "Frames: Movies S1 and S2 of Liu et al., ACS Nano 15 (2021) 8638, CC BY-NC 4.0; boxes, lines and plots added.", fontsize=8)
    fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(HERE / "movies.png", dpi=110)
    (HERE / "results" / "movies.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

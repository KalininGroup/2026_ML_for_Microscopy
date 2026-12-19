"""Figure of the README. python figure.py -> before_after.png, drawn from results/figure_images.npz (needs only numpy, scipy, matplotlib).
To make the images again (the first needs the kit, TEM-view and coarse8.pt; the second the film from make_potentials.py and a saved line ROUND in results/time_limit.txt):
python figure.py microscope SEED      both alignments on the organisers' simulator, 3-5 minutes
python figure.py film FILM CASE       the thin film before and after, from the errors that the program left"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "ext/TEM-view-hackathon-2026/kit")); FILE = HERE / "results/figure_images.npz"


def save(**new): old = dict(np.load(FILE)) if FILE.exists() else {}; old.update(new); np.savez_compressed(FILE, **old)


def microscope(seed):
    import temview_kit as tk, submission as sub
    m = tk.connect(); m.set(kV=200); m.challenge("corrector-ronch", seed=seed); m.aberrations(Cs_um=0); ronch = lambda: np.asarray(m.acquire().arrays["pattern"], "f2")
    a = ronch(); sa = m.score(); sub.corrector(m); b = ronch(); sb = m.score(); m.set(kV=200); task = m.challenge("tem-focus-stig", seed=seed); tem = lambda: np.asarray(m.acquire().image, "f4")
    q = m.acquire(); c = np.asarray(q.image, "f4"); sc = m.score(); sub.align(m, task); d = tem(); sd = m.score(); m.close()
    save(corr_before=a, corr_after=b, tem_before=c, tem_after=d, pixel_A=q.calibration["pixel_A"], seed=seed, scores=[x["score"] for x in (sa, sb, sc, sd)], focus=[sc["df_err_nm"], sd["df_err_nm"]], stig=[sc["A1_true_nm"], sd["A1_true_nm"]]); print(sa, sb, sc, sd)


def film(name, case):
    from robust_submission import focuses, noisy
    from second_round_test import FILMS
    from sim2 import Wide
    folder, kw = FILMS[name]; M = Wide(str(HERE / folder / f"pot_{case}.npz"), "cpu"); start = np.load(HERE / folder / f"pot_{case}.npz")["p"]; one = np.eye(10)[0]; g = np.random.default_rng(1); z = focuses(**kw)
    line = [l.split("|") for l in open(HERE / "results/time_limit.txt") if l.startswith(f"ROUND|{name}|{case}|")][0]; left = np.array(json.loads(line[11])) - M.thick / 20 * one      # the error counts the focus from the middle of the film
    x = [noisy((sum(M.image(q + d * one) for d in z) / len(z)).numpy(), kw.get("dose", 0), g).astype("f2") for q in (start, left)]
    save(film_before=x[0], film_after=x[1], film=f"{name}{case}", film_error=[float(line[3]), float(line[6])])


def draw():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    d = np.load(FILE); fig, ax = plt.subplots(2, 4, figsize=(14, 7.9), layout="constrained"); E = (-48.6, 48.6, 48.6, -48.6); px = float(d["pixel_A"]); s = d["scores"]

    def ronch(a, z, title, weak):
        z = z.astype(float); y, x = np.indices(z.shape); i = z[np.hypot(x - len(z) / 2 + .5, y - len(z) / 2 + .5) * 97.2 / len(z) < 30]; v = (i.mean() - 3.5 * i.std(), i.mean() + 3.5 * i.std()) if weak else (0, np.percentile(z, 99.5))
        a.imshow(z, cmap="gray", extent=E, vmin=v[0], vmax=v[1]); a.add_patch(plt.Circle((0, 0), 30, fill=False, ec="#f47230", lw=1.8, ls="--")); a.set_xlabel("angle (mrad)"); a.set_title(title, fontsize=12)

    def image(a, z, title):
        n = int(60 / px); a.imshow(z[:n, :n], cmap="gray", extent=(0, n * px / 10, n * px / 10, 0), vmin=np.percentile(z, .5), vmax=np.percentile(z, 99.5)); a.set_xlabel("nm"); a.set_title(title, fontsize=12)

    def rings(a, z, title):
        n = min(z.shape); z = z[:n, :n].astype(float); w = np.hanning(n); f = gaussian_filter(np.sqrt(np.abs(np.fft.fftshift(np.fft.fft2((z - z.mean()) * np.outer(w, w))))), 1.5); k = 5 / px
        a.imshow(f, cmap="gray", extent=(-k, k, k, -k), vmin=np.percentile(f, 2), vmax=np.percentile(f, 99.6)); h = min(k, 6); a.set_xlim(-h, h); a.set_ylim(h, -h); a.set_xlabel("1/nm"); a.set_title(title, fontsize=12)
    ronch(ax[0, 0], d["corr_before"], f"Corrector, before: score {s[0]}", 0); ronch(ax[0, 1], d["corr_after"], f"After: score {s[1]}, flat inside the circle", 0)
    e = d["film_error"]; ronch(ax[0, 2], d["film_before"], f"Thin film, before: {e[0]:.0f} x the limit", 1); ronch(ax[0, 3], d["film_after"], f"After: a FAILURE, {e[1]:.1f} x the limit", 1); ax[0, 3].title.set_color("#b3261e")
    image(ax[1, 0], d["tem_before"], f"TEM image, before: score {s[2]}"); image(ax[1, 1], d["tem_after"], f"After: score {s[3]}, looks the same"); rings(ax[1, 2], d["tem_before"], "Its Fourier transform, before: oval rings"); rings(ax[1, 3], d["tem_after"], "After: one wide, round ring")
    fig.savefig(HERE / "before_after.png", dpi=100)


if __name__ == "__main__":
    if sys.argv[1:2] == ["microscope"]: microscope(int(sys.argv[2]))
    elif sys.argv[1:2] == ["film"]: film(sys.argv[2], int(sys.argv[3]))
    else: draw()

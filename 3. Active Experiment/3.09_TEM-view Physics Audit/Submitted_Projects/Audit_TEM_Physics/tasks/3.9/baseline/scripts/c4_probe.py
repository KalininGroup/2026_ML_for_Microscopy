"""Challenge 4 (task 3.9) probes: jury-scored, so no scorer. Three cheap reproducible checks to see how fast a
candidate finding turns up: (1) first Thon-ring zero vs CTF theory (the notebook's example, completed),
(2) reference CTF fitter bias vs defocus on noise-free images, (3) hidden-value leak paths in the sealed scope."""
import os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repo/kit")); os.environ.setdefault("TEMVIEW_ROOT", str(ROOT / "TEM-view"))
import temview_kit as tk
tem = tk.connect(); lam = 0.02508
Cs = tem.profile()["CsUnc"] * 1e7
print("(1) first CTF zero, theory vs radial power spectrum minimum")
for dfnm in (-60, -100, -150):
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=dfnm); tem.aberrations(A1=(0, 0))
    acq = tem.acquire(); img = acq.image; pix = acq.calibration["pixel_A"]; n = img.shape[0]
    k = np.linspace(0.02, 0.5, 4000); chi = np.pi * lam * dfnm * 10 * k**2 + 0.5 * np.pi * Cs * lam**3 * k**4
    s = np.sin(chi); k0 = k[np.nonzero(np.sign(s[1:]) != np.sign(s[:-1]))[0][0]]
    f = np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * np.outer(np.hanning(n), np.hanning(n))))) ** 2
    Y, X = np.indices(f.shape); r = np.hypot(Y - n // 2, X - n // 2).astype(int)
    p = np.bincount(r.ravel(), f.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    kk = np.arange(len(p)) / (n * pix); lo, hi = np.searchsorted(kk, 0.6 * k0), np.searchsorted(kk, 1.4 * k0)
    sm = np.convolve(np.log(p), np.ones(3) / 3, "same"); km = kk[lo + sm[lo:hi].argmin()]
    print(f"   defocus {dfnm} nm: theory {k0:.3f} 1/A, measured minimum {km:.3f} 1/A (bin {1/(n*pix):.3f} 1/A)")
print("(2) reference fitter on noise-free images, no astigmatism: fitted minus true defocus (nm)")
errs = []
for dfnm in range(-150, -10, 10):
    tem.set(defocus_nm=dfnm); a = tem.acquire(); r = tem.fit_ctf_image(a.image, a.calibration["pixel_A"], 200, 1.2)
    errs.append((dfnm, round(r["defocus_nm"] - dfnm, 1), r["astigmatism_nm"]))
print("   (true, error, spurious astig):", errs)
print("(3) leak checks inside tk.Sealed during a corrector challenge (dev seed 5)")
tem.set(kV=200); tem.challenge("corrector-ronch", seed=5); s = tk.Sealed(tem, budget=150, knob_cs_um=0.0)
st = s.state(); print("   sealed state keys:", sorted(st)); print("   sealed aberrations():", s.aberrations())
acq = s.acquire(); print("   sealed acquire meta:", acq.meta)
for cmd in ("autotune", "auto tune", "reveal", "help"):
    try: print(f"   command({cmd!r}) ->", str(s.command(cmd))[:160], "| score now", tem.score()["score"])
    except Exception as e: print(f"   command({cmd!r}) raised {type(e).__name__}: {str(e)[:120]}")
try: print("   analyze() in ronch mode ->", str(s.analyze())[:200])
except Exception as e: print(f"   analyze() raised {type(e).__name__}: {str(e)[:160]}")
tem.end_challenge(); tem.close()

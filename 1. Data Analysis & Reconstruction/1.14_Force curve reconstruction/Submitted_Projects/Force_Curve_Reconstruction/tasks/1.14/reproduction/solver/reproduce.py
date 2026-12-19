# /// script
# requires-python = "==3.12.*"
# dependencies = ["nanosurf==2.0.7", "numpy>=2.3,<2.6", "scipy==1.18.1", "h5py==3.16.0"]
# ///
"""Rebuild force curves from a few points and score them. One command, public data only:

    uv run reproduce.py                 development rows 0-69, 15 points, 7-fold test (about 20 s)
    uv run reproduce.py --points 8 15 38
    uv run reproduce.py --final         the final test: learn on rows 0-69, score rows 75-99

The headline number (7.21 % -> 1.07 %) comes from rows 75-99. The authors scored those rows once,
on 16 Dec 2026, with final/check.py. The saved output is final/locked.txt. The default command uses
the development rows, so its numbers are close to the headline but not the same.
The data is the SBS-PS example map inside the nanosurf 2.0.7 Python package (MIT licence)."""
import argparse, hashlib, json, os, pathlib, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "3")
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / d) for d in ("common", "a", "b")]
import numpy as np
import a, b                                  # the two frozen methods
import score114 as S                         # the scorer

FROZEN = {"a/a.py": "05c280df4ea4069ac4d99290b93b9ef72e9b8858de8ada666935214890c5ada5",
          "b/b.py": "782aabd1dd54f49e060d3d710d69d0c154956b538119840b72957b1175367128"}
METHODS = {"straight lines": (lambda m, train: S.uniform(m), lambda train, Y, i: np.stack([np.interp(np.arange(S.N), i, y) for y in Y])),
           "ours, chosen points": (a.positions, a.fit_predict),
           "other model, even points": (b.positions, b.fit_predict)}
KEYS = ("rmse", "peak", "adhesion")


def score(train, test, m):
    """Each method sees full training curves and only the m kept values of every test curve."""
    out = {}
    for name, (positions, fit_predict) in METHODS.items():
        i = np.sort(np.asarray(positions(m, train)))
        out[name] = S.errors(np.asarray(fit_predict(train, test[:, i].copy(), i)), test)
    return out


def development(m):
    """Seven tests of ten rows each. Training leaves out five rows on both sides of the test block."""
    F, r = S.curves("Forward", "dev"); parts = []
    for k in range(7):
        parts.append(score(F[(r < 10 * k - 5) | (r >= 10 * k + 15)], F[r // 10 == k], m))
    return {n: {q: np.concatenate([p[n][q] for p in parts]) for q in KEYS} for n in METHODS}


def show(title, E, saved=None):
    print(f"\n{title}\n  {'median error, % of curve range':32s}{'curve':>8s}{'peak':>8s}{'adhesion':>10s}")
    for n in METHODS:
        v = [float(np.median(E[n][q])) for q in KEYS]
        print(f"  {n:32s}{v[0]:8.2f}{v[1]:8.2f}{v[2]:10.2f}" + (f"   saved: {saved[n][0]:.2f} {saved[n][1]:.2f} {saved[n][2]:.2f}" if saved else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--points", type=int, nargs="+", default=[15], help="points kept of 150 (saved results exist for 8, 15, 38)")
    p.add_argument("--final", action="store_true", help="score rows 75-99 instead of the development rows")
    q = p.parse_args(); t = time.time()
    for f, h in FROZEN.items():
        assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h, f"{f} is not the frozen version"
    final = json.loads((HERE / "results/final_rows.json").read_text()); dev = json.loads((HERE / "results/development.json").read_text())
    key = dict(zip(METHODS, ("linear", "ours", "even")))
    for m in q.points:
        if q.final:
            train = S.curves("Forward", "dev")[0]
            for seg in ("Forward", "Backward"):
                s = final.get(f"{seg}|{m}"); show(f"FINAL rows 75-99, {seg} scan, {m} of 150 points", score(train, S.curves(seg, "locked")[0], m), s and {n: [s[k][x][0] for x in KEYS] for n, k in key.items()})
        else:
            s = dev.get(str(m)); show(f"DEVELOPMENT rows 0-69, Forward scan, {m} of 150 points", development(m), s and {n: s[k] for n, k in key.items()})
    if not q.final:
        f = final["Forward|15"]
        print(f"\nHeadline, not recomputed here (final rows 75-99, scored once, 15 points): curve error {f['linear']['rmse'][0]:.2f} % -> {f['ours']['rmse'][0]:.2f} %, adhesion {f['linear']['adhesion'][0]:.2f} % -> {f['ours']['adhesion'][0]:.2f} %, peak {f['linear']['peak'][0]:.2f} and {f['ours']['peak'][0]:.2f} % (a tie).")
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()

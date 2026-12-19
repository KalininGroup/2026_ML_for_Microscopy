"""Locked run of the margin confirmation test (protocol: PREREG.md). Resumable, one thread, CPU hard fitter.

It refuses to run unless LOCK.json exists and the digests of PREREG.md, mcommon.py, run_test.py and analyze.py match.
Every fit appends one row (decision statistics plus the full 86 x 4 chi^2 table) to the output file.

Usage: python run_test.py --offgrid DIR --boundary DIR --out stats.jsonl [--budget SECONDS]
"""
import argparse, json, time
from datetime import datetime, timezone
from pathlib import Path
import mcommon as mc
import numpy as np

HERE = Path(__file__).resolve().parent
LOCKED = ("PREREG.md", "mcommon.py", "run_test.py", "analyze.py")


def check_lock():
    f = HERE / "LOCK.json"
    if not f.exists():
        raise SystemExit("LOCK.json is missing: the protocol must be locked before any test condition is scored")
    lock = json.loads(f.read_text())
    for n in LOCKED:
        if mc.sha256(HERE / n) != lock["sha256"][n]:
            raise SystemExit(f"{n} differs from the locked digest")
    return lock


def jobs():
    for b, (cond, rep) in enumerate(mc.CONDITIONS):
        for group in ("L", "M", "U", "O", "Q"):
            keys, loo = mc.GROUPS[group]
            for key in keys:
                for win in mc.WINDOWS:
                    yield dict(id=f"{cond}{rep}|{group}|{key}|{win}", block=b, cond=cond, rep=rep, group=group,
                               material=key, window=win, loo=loo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offgrid", required=True); ap.add_argument("--boundary", required=True)
    ap.add_argument("--out", default=str(HERE / "stats.jsonl")); ap.add_argument("--budget", type=float, default=150.0)
    a = ap.parse_args()
    t0 = time.time()
    lock = check_lock()
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(s)["id"] for s in out.read_text().splitlines() if s.strip()}
    todo = [j for j in jobs() if j["id"] not in done]
    print(f"locked {lock['utc']}; {len(done)} rows done, {len(todo)} to do", flush=True)
    if todo:
        from chid.fit import Fitter
        fitter = Fitter("hard")
        v, g = mc.axes(); masks = mc.window_masks(v, g)
        cas_cache, map_cache = {}, {}
        with out.open("a") as fh:
            for j in todo:
                if time.time() - t0 > a.budget:
                    print("budget reached before", j["id"]); break
                i = mc.MAT_INDEX[j["material"]]; mat = mc.MATERIALS[i]
                if j["material"] not in cas_cache:
                    cas_cache[j["material"]] = mc.cascade_of(mat, a.offgrid, a.boundary)
                mk = (j["material"], j["cond"], j["rep"])
                if mk not in map_cache:
                    map_cache[mk] = mc.render(cas_cache[j["material"]], j["cond"], i, j["rep"], v, g)
                Z, p, glitch, nu_true = map_cache[mk]
                mb, mg = masks[j["window"]]
                t1 = time.time()
                T, npix = mc.fit_window(fitter, Z[np.ix_(mb, mg)], v[mb], g[mg], exclude=mat["src"] if j["loo"] else None)
                s = mc.statistics(T, npix, mat["truth"][0])
                cols = np.flatnonzero(mg)
                row = dict(j, material_index=i, truth=list(mat["truth"]), exclude=mat["src"] if j["loo"] else None, **s,
                           nu_window=[float(nu_true[mg].min()), float(nu_true[mg].max())],
                           n_glitch=int(sum(c in set(glitch) for c in cols.tolist())), params=p,
                           chi2=[None if not np.isfinite(r).all() else [float(x) for x in r] for r in T],
                           seconds=round(time.time() - t1, 2), utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
                fh.write(json.dumps(row) + "\n"); fh.flush()
                print(f"{row['id']:48s} theta {row['theta_hat']:.2f} margin {row['margin']:.4f} loss {row['loss_pp']:.5f} "
                      f"wrong {int(row['wrong'])} {row['seconds']} s", flush=True)
    n = len([s for s in out.read_text().splitlines() if s.strip()]) if out.exists() else 0
    print(f"rows {n} of {len(list(jobs()))}; elapsed {time.time() - t0:.1f} s")

"""The question of the challenge: pixels fixed in advance, the same for every method. How many are needed, and must the image be rebuilt first?
python same_pixels.py WORKERS        after learn.sh (the two networks); under 20 minutes on 16 processors, no graphics card needed
direct, network      a network marks the defects from the measured pixels (learn.py, find)
direct, crystal fit  a perfect crystal is fitted to the measured pixels, each selenium site is judged (direct.py)
rebuilt by network   a network fills the missing pixels (learn.py, fill), then the crystal fit judges the filled image
rebuilt linearly     linear interpolation, then the crystal fit
One decision limit per method and fraction, from 20 development images; the 30 test images are only scored.
python same_pixels.py lead      only the last step: is the direct network really ahead? Same images, difference of F1 with its 95 % interval, all defects and selenium only -> results/lead.json
-> results/same_pixels.json (precision, recall, F1 with 95 % interval over images, position error, time) and results/found.npz (what was reported on each test image)"""
import json, os, pathlib, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import get_context
from evaluate import fill, prf, FULL
from direct import *
PAR = json.load(open(pathlib.Path(__file__).resolve().parent / "results/par.json")); HERE = pathlib.Path(__file__).resolve().parent / "results"
FRACTIONS = (.02, .05, .1, .25, .35, .5, .7, 1.); METHODS = ("direct, network", "direct, crystal fit", "rebuilt by network", "rebuilt linearly"); MARK = .5          # marks are measured from the edge of the image, pixel indices from the centre of the first pixel


def site_job(a):
    """x, log odds and seconds of one image by one of the three routes that end in the crystal fit."""
    i, f, how, J = a; I, _ = load(i); M = mask(i, f); t = time.time()
    if how == "direct, crystal fit": x, _, _, l, _ = detect(I, M, PAR)
    else: x, _, _, l, _ = detect(fill(I, M, "linear") if J is None else J, FULL, PAR)
    return x, l, time.time() - t


def network_job(a):
    """The two networks in full precision: 16-bit numbers make neighbouring pixels equal and one defect is then reported twice."""
    import torch
    from learn import UNet, peaks, OUT
    i, f = a; torch.set_num_threads(1); I, _ = load(i); M = mask(i, f); out = []
    for k in ("find", "fill"):
        net = UNet().eval(); net.load_state_dict(torch.load(OUT / f"{k}.pt", map_location="cpu")); t = time.time()
        with torch.no_grad(): o = net(*(torch.tensor(q.astype(np.float32))[None, None] for q in ((I - 55) / 25, M)))[0, 0].numpy()
        out.append((o, time.time() - t))
    (o, t1), (z, t2) = out; x, l = peaks(o); return x, l, t1, np.where(M, I, z * 25 + 55).astype(np.float32), t2


def rows(S, pool, f):
    """Per method, the tuples that evaluate.prf reads, one per image."""
    n = pool.map(network_job, [(i, f) for i in S], chunksize=1); out = {"direct, network": [(x, l, t) for x, l, t, _, _ in n]}
    out["direct, crystal fit"] = pool.map(site_job, [(i, f, "direct, crystal fit", None) for i in S], chunksize=1)
    if f < 1:
        out["rebuilt by network"] = [(x, l, t + m[4]) for (x, l, t), m in zip(pool.map(site_job, [(i, f, "", m[3]) for i, m in zip(S, n)], chunksize=1), n)]
        out["rebuilt linearly"] = pool.map(site_job, [(i, f, "rebuilt linearly", None) for i in S], chunksize=1)
    R = {}
    for k, v in out.items():
        R[k] = []
        for i, (x, l, t) in zip(S, v): d = load(i)[1]; h = match(x, d); R[k].append((i, f, k, l, h, np.where(h >= 0, np.linalg.norm(x - d[np.maximum(h, 0)] + MARK, axis=1), np.nan), len(d), t, x))
    return R


def lead():
    """F1 of the direct network minus F1 of the network that rebuilds, on the same images and pixels. 'selenium only' leaves out the defects that the crystal fit cannot report."""
    Z = np.load(HERE / "found.npz"); out = []; g = np.random.default_rng(0)
    for f in FRACTIONS[:-1]:
        for only in (False, True):
            C = []
            for i in split()[2]:
                d = load(i)[1]; off = np.isin(np.arange(len(d)), Z[f"not_selenium/{i}"]); c = [len(d) - off.sum() * only]
                for k in ("direct, network", "rebuilt by network"): x = Z[f"{k}/{f}/{i}"] / 8; h = match(x, d); drop = (only & (h >= 0) & off[np.maximum(h, 0)]).sum(); c += [(h >= 0).sum() - drop, len(x) - drop]
                C.append(c)
            C = np.array(C); F = lambda t: 2 * t[..., 1] / (t[..., 2] + t[..., 0]) - 2 * t[..., 3] / (t[..., 4] + t[..., 0]); b = F(C[g.integers(len(C), size=(2000, len(C)))].sum(1)); out.append(dict(pixels=f, defects="selenium only" if only else "all", lead_f1=round(float(F(C.sum(0))), 4), lo=round(float(np.quantile(b, .025)), 4), hi=round(float(np.quantile(b, .975)), 4))); print(out[-1])
    (HERE / "lead.json").write_text("[\n" + ",\n".join(map(json.dumps, out)) + "\n]\n")


if __name__ == "__main__":
    dev, _, test = split(); fetch(*dev[::3], *test)
    if sys.argv[1] == "lead": lead(); sys.exit()
    table, found = [], {}; g = np.random.default_rng(0); t0 = time.time()
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        off = {}                                                                       # marked defects that are not on a selenium site (more than 5 pixels away), from the full image
        for i, (x, _, _) in zip(test, pool.map(site_job, [(i, 1., "direct, crystal fit", None) for i in test], chunksize=1)): d = load(i)[1]; off[i] = np.linalg.norm(x[:, None] - d[None], axis=2).min(0) > 5; found[f"not_selenium/{i}"] = np.flatnonzero(off[i]).astype(np.int16)
        for f in FRACTIONS:
            A, B = rows(dev[::3], pool, f), rows(test, pool, f)
            for k in METHODS:
                if k not in B: continue
                thr = prf(A[k]); s = prf(B[k], thr); per = np.array([[(r[4][r[3] >= thr] >= 0).sum(), (r[3] >= thr).sum(), r[6]] for r in B[k]]); b = per[g.integers(len(per), size=(2000, len(per)))].sum(1); F = 2 * b[:, 0] / (b[:, 1] + b[:, 2])
                hit = [np.isin(np.flatnonzero(off[r[0]]), r[4][r[3] >= thr]).sum() for r in B[k]]; n_off = sum(off[r[0]].sum() for r in B[k])
                shift = np.concatenate([(r[8] - load(r[0])[1][np.maximum(r[4], 0)] + MARK)[(r[4] >= 0) & (r[3] >= thr)] for r in B[k]]).mean(0)
                table.append(dict(method=k, pixels=f, f1=s["f1"], lo=np.quantile(F, .025), hi=np.quantile(F, .975), precision=s["precision"], recall=s["recall"], position_error_pm=s["px"] * 284.2 / 13.78, mean_shift_px=shift.round(2).tolist(), seconds=float(s["sec"]), not_selenium_found=int(sum(hit)), not_selenium=int(n_off), limit=thr, best_possible_f1=s["best_f1"]))
                for r in B[k]: found[f"{k}/{f}/{r[0]}"] = np.round(r[8][r[3] >= thr] * 8).astype(np.int16)                       # eighths of a pixel
                q = table[-1]; print(f"{100*f:5.0f} % {k:20s} F1 {q['f1']:.3f} [{q['lo']:.3f}-{q['hi']:.3f}] P {q['precision']:.3f} R {q['recall']:.3f} {q['position_error_pm']:.1f} pm shift {q['mean_shift_px']} {q['seconds']:.2f} s, not selenium {q['not_selenium_found']} of {n_off}, best {q['best_possible_f1']:.3f}  ({time.time()-t0:.0f} s)", flush=True)
    (HERE / "same_pixels.json").write_text("[\n" + ",\n".join(json.dumps({a: round(float(b), 4) if isinstance(b, (float, np.floating)) else b for a, b in r.items()}) for r in table) + "\n]\n"); np.savez_compressed(HERE / "found.npz", **found); lead()

"""Lengths on every sample of a folder of the kit. From this folder:
python lengths_eval.py agent eval OUT 5 [S1,S2,...]   the whole agent for 300 s; lengths from the wide views it takes anyway
                                                      (CLOSE=S18 before the command also keeps the close views of S18)
python lengths_eval.py wide  eval OUT 5 [S1,S2,...]   only the first 10 wide views, 30 s of microscope time
python lengths_eval.py table eval OUT                 errors from the saved readings: OUT_S1.npz, ... -> table and OUT_lengths.csv
python lengths_eval.py rivals eval OUT                the same errors for short and long samples, and for simpler ways to use the readings"""
import csv, itertools, os, pathlib, re, sys
import numpy as np
from scipy.stats import norm
import lengths as L
from prior import reactor

KIT, T = pathlib.Path("../../ext/tem_cnt_data"), (30, 60, 120, 300)


def truth(text):
    """Quantiles of the lengths (nm) the sample is drawn from: one lognormal for all its tubes, cut at 4 medians by the simulator."""
    m, s = (float(v) for v in re.search(r"^length = \[(.*)\]", text, re.M)[1].split(",")); return m, np.minimum(m * np.exp(s * norm.ppf(L.Q)), 4 * m)


def measure(mode, f, out, seed):
    import temtwin
    from agent import Eyes, fields, run
    from scope_modes import MODES, N
    scope, _ = temtwin.open(f"{f.parent.name}-{f.stem}", samples=[f.read_text()], seed=seed, n=N); rows, views, close = [], [], []

    class Watch(Eyes):
        """The agent's own networks; on the way, the length reader looks at each wide view."""
        def maps(self, m, img):
            p = super().maps(m, img)
            if m == "survey": R = L.read(p); rows.append(np.c_[np.full(len(R), scope.t - t0), np.full(len(R), len(views)), R]); views.append(np.asarray(img, np.float32))
            else: close.append((scope.t - t0, np.asarray(img, np.float32)))
            return p
    eyes, t0, est, keep = Watch("weights"), scope.t, {}, []
    if mode == "agent": est, _, _ = run(scope, reactor(f.read_text()), eyes, 300., keep=keep)
    else:
        scope.set(MODES["survey"])
        for x, y in itertools.islice(fields(), 10): scope.move_to(x, y); eyes.maps("survey", scope.acquire().data)
    k = np.array([[q["t"], *q["survey"], *q["zoom"], *q["pos"]] for q in keep]).reshape(-1, 15)
    np.savez(f"{out}_{f.stem}.npz", R=np.concatenate(rows), end=scope.t - t0, views=np.stack(views), keep=k, **{f"d{t}": e for t, e in est.items()})
    if f.stem in os.environ.get("CLOSE", "").split(",") and mode == "agent": np.savez(f"{out}_{f.stem}_close.npz", t=[c[0] for c in close], x=np.stack([c[1] for c in close]).astype(np.float16))
    print(f.stem, "wide views", len(views), "whole tubes used", len(L.usable(np.concatenate(rows)[:, 2:])), "time", round(scope.t - t0, 1), flush=True)


def table(files, out):
    """Mean over the samples of the 1-Wasserstein distance, in nm and as a share of the sample's median length."""
    rows, csvrows = {}, []
    for f in files:
        z, log = np.load(f"{out}_{f.stem}.npz"), reactor(f.read_text()); m, tr = truth(f.read_text()); R = z["R"]; none = L.estimate(R[:0, 2:], log)
        e = lambda q: float(np.abs((none if q is None else q) - tr).mean()); times = T if z["end"] > 60 else (30,)
        u = [L.usable(R[R[:, 0] <= t, 2:]) for t in times]; line = dict(log=[e(none)] * len(u), histogram=[e(L.histogram(v, False)) for v in u], ours=[e(L.estimate(v, log)) for v in u], count=[len(v) for v in u], views=[len(np.unique(R[R[:, 0] <= t, 1])) for t in times])
        for k, v in line.items(): rows.setdefault(k, []).append(v)
        csvrows.append([f.stem, round(m), *(round(x, 1) for x in (line["log"][-1], *line["histogram"], *line["ours"])), line["count"][-1]]); rows.setdefault("m", []).append(m)
    m = np.array(rows.pop("m"))[:, None]; print(len(files), "samples; microscope time", times)
    for k, v in rows.items():
        v = np.array(v, float); print(f"{k:10s}", "median" if k in ("count", "views") else "mean", *((np.median(v, 0).round(1),) if k in ("count", "views") else (v.mean(0).round(0), "nm", (100 * v / m).mean(0).round(1), "% of the median length; worst", (100 * v / m).max(0).round(0))))
    o, l, h = (np.array(rows[k])[:, -1] for k in ("ours", "log", "histogram")); print("last column: ours better than the log in", (o < l).sum(), "than the histogram in", (o < h).sum(), "; no tube usable in", (np.array(rows["count"])[:, -1] == 0).sum())
    with open(f"{out}_lengths.csv", "w") as g: w = csv.writer(g); w.writerow(["sample", "true_median_nm", "log_only_nm", *[f"{k}_{t}s_nm" for k in ("histogram", "ours") for t in times], "tubes_used"]); w.writerows(csvrows)


def rivals(files, out, short=1200):
    """Mean error (% of the median length) at each time. Without a usable tube every rival answers with the log, except 'images only'."""
    E, S = {}, []
    for f in files:
        z, log = np.load(f"{out}_{f.stem}.npz")["R"], reactor(f.read_text()); m, tr = truth(f.read_text()); S.append(m < short); none = L.estimate(z[:0, 2:], log)
        for t in T:
            r = z[z[:, 0] <= t, 2:]; u = L.usable(r); h = L.histogram(u, False)
            way = {"our method": L.estimate(u, log), "reactor log only": none, "histogram": h, "histogram, corrected for cut tubes": L.histogram(u), "images only: our method without the log": L.estimate(u, log, sd=None),
                   f"log if it predicts over {short} nm, else histogram": none if L.log_law(log) >= short else h, **{f"histogram of tubes read over {c} nm": L.histogram(r[(r[:, 3] > 0) & (r[:, 1] > c)], False) for c in (0, 1, 1.5, 2.5, 3, 4)}}
            for k, q in way.items(): E.setdefault(k, []).append(100 * np.abs((none if q is None else q) - tr).mean() / m)
    S = np.array(S); print(f"% of the median length at {T} s; all {len(S)} samples | {S.sum()} with median under {short} nm | {(~S).sum()} over")
    for k, v in E.items(): v = np.reshape(v, (-1, len(T))); print(f"{k:48s}", " | ".join(" ".join(f"{x:5.1f}" for x in v[q].mean(0)) for q in (S | True, S, ~S)))


if __name__ == "__main__":
    mode, folder, out = sys.argv[1:4]; F = sorted((KIT / folder).glob("*.toml"), key=lambda f: int(f.stem[1:]))
    if mode == "table": table(F, out)
    elif mode == "rivals": rivals(F, out)
    else:
        for f in F:
            if len(sys.argv) < 6 or f.stem in sys.argv[5].split(","): measure(mode, f, out, int(sys.argv[4]))

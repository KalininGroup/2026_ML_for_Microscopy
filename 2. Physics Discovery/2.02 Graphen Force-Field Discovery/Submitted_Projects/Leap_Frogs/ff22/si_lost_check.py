"""Are the "lost" Si of the movie really gone? (region of film_start.py)
A Si counts as lost when the finder has no Si within 2.9 A in the next frame. Here the next frame's image is asked
instead: is there still an atom of Si brightness within 2.9 A of the old position (registered, track.npz)?
Brightness = image smoothed with a 0.45 A Gaussian; threshold halfway between the median level on the finder's C atoms
and on its Si atoms. The brightest pixel within 2.9 A gives the new position if it is above the threshold.
-> si_lost_check.json"""
import json, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from common import load, PX

S, F = load(); T = np.load("track.npz", allow_pickle=True); R, cls, to0 = T["R"], T["cls"], T["to0"]; mp = np.load("film_start_map.npz")
gt = cKDTree(np.stack([mp["row_A"], mp["col_A"]], -1).reshape(-1, 2)); inreg = lambda p: gt.query(p)[0] < 0.3
G = [gaussian_filter(s.astype(float), 0.45 / PX) for s in S]
at = lambda t, rc: G[t][np.clip(np.round(rc[:, 0]).astype(int), 0, 511), np.clip(np.round(rc[:, 1]).astype(int), 0, 511)]
lc = np.array([np.median(at(t, F[t][F[t][:, 2] == 0][:, :2])) for t in range(len(S))])   # C level per frame
ls = np.array([np.median(at(t, F[t][F[t][:, 2] == 1][:, :2])) for t in range(len(S))])   # Si level per frame
thr = lc + 0.5 * (ls - lc)
fp = np.mean([np.mean(at(t, F[t][F[t][:, 2] == 0][:, :2]) > thr[t]) for t in range(len(S))])
fn = np.mean([np.mean(at(t, F[t][F[t][:, 2] == 1][:, :2]) < thr[t]) for t in range(len(S))])
yy, xx = np.mgrid[-19:20, -19:20]; disk = np.hypot(yy, xx) * PX <= 2.9
rows = []  # frame, finder move, image: Si-bright atom within 2.9 A?, its distance
for t in range(len(R) - 1):
    X = R[t].astype(float); si = X[cls[t] == 1]; nx = R[t + 1].astype(float)[cls[t + 1] == 1]; M = to0[t + 1]
    for p in si[inreg(si)] if len(si) else []:
        r = np.hypot(*(nx - p).T).min() if len(nx) else 9.9
        q = (p - M[2]) @ np.linalg.inv(M[:2]) / PX; r0, c0 = int(round(q[0])), int(round(q[1]))  # position in frame t+1, px
        if not (19 <= r0 < 512 - 19 and 19 <= c0 < 512 - 19): rows.append((t, r, -1, np.nan)); continue
        w = np.where(disk, G[t + 1][r0 - 19:r0 + 20, c0 - 19:c0 + 20], -np.inf); k = np.unravel_index(np.argmax(w), w.shape)
        rows.append((t, r, int(w[k] > thr[t + 1]), float(np.hypot(k[0] - 19 + r0 - q[0], k[1] - 19 + c0 - q[1]) * PX)))
A = np.array(rows); lost = A[A[:, 1] > 2.9]; n = len(A)
cat = lambda d: "stay_lt_0p5" if d <= 0.5 else "move_0p5_1p1" if d <= 1.1 else "jump_1p1_2p9"
re = {"out_of_view": int((lost[:, 2] < 0).sum()), "no_si_bright_atom_within_2p9": int((lost[:, 2] == 0).sum())}
for x in lost[lost[:, 2] == 1]: re[cat(x[3])] = re.get(cat(x[3]), 0) + 1
kept = A[A[:, 1] <= 2.9]; chk = {}  # control: the same question for Si the finder kept
for x in kept: key = "no_si_bright_atom_within_2p9" if x[2] == 0 else "out_of_view" if x[2] < 0 else "si_bright_atom_found"; chk[key] = chk.get(key, 0) + 1
jump_f = int(((A[:, 1] > 1.1) & (A[:, 1] <= 2.9)).sum()); nv = n - re["out_of_view"]
out = dict(si_frames_in_region=n, finder=dict(jump_1p1_2p9=jump_f / n, lost_gt_2p9=len(lost) / n),
           threshold=dict(c_level=float(lc.mean()), si_level=float(ls.mean()), c_atoms_above=float(fp), si_atoms_below=float(fn)),
           lost_reclassified=re, control_si_kept_by_finder=chk,
           corrected=dict(n=nv, jump_1p1_2p9=(jump_f + re.get("jump_1p1_2p9", 0)) / nv, lost=re["no_si_bright_atom_within_2p9"] / nv,
                          move_0p5_1p1=(int(((A[:, 1] > .5) & (A[:, 1] <= 1.1)).sum()) + re.get("move_0p5_1p1", 0)) / nv))
json.dump(out, open("si_lost_check.json", "w"), indent=1)
for k, v in out.items(): print(k, v)

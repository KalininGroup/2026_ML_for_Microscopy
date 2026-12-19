"""Count knock-on vacancy formation in pristine graphene regions of the movie (for the joint fit in bayes2d.py).

Pristine C in frame t: class C, exactly 3 C neighbours within 1.75 Å, each neighbour also 3-coordinated (all-C), no Si
within R_SI and no under-coordinated atom (edge) within R_EDGE. Event: no atom within R_MATCH of its registered position
in frames t+1 AND t+2 while all 3 of its neighbours are still found in both (an isolated single vacancy; patches lost
by the finder are not knock-on events), no other atom of frame t lost within R_ISO (whole rows/patches that vanish
together are finder or registration artifacts), and the frame-t position inside the field in both frames (margin). Registered coordinates from track.npz (track.py, frame-to-frame affine).
k is an upper bound on knock-on events (finder misses, sputtering by other paths, vacancies filled within one frame
would be missed: rare at this dose). Output pristine_sputter.json: n (C-frame exposures), k, event list.
Usage (from ff22/): python pristine_sputter.py"""
import json, numpy as np
from scipy.spatial import cKDTree

R_BOND, R_SI, R_EDGE, R_MATCH, MARGIN, R_ISO = 1.75, 5.0, 4.0, 0.7, 3.0, 5.0

z = np.load("track.npz", allow_pickle=True); R, cls, to0 = list(z["R"]), list(z["cls"]), z["to0"]
T = len(R)


def field_mask(t, pts):
    """True if pts (frame-0 coords) map inside frame t's field of view with MARGIN (Å)."""
    M = to0[t]; A, b = M[:2], M[2]
    raw = (pts - b) @ np.linalg.inv(A)  # frame-0 -> raw frame-t coords (row-vector convention)
    L = 512 * float(z["PX"])
    return np.all((raw > MARGIN) & (raw < L - MARGIN), axis=1)


n, events, raw, per_frame = 0, [], [], []
for t in range(T - 2):
    x, c = R[t], cls[t]; tr = cKDTree(x)
    nb = tr.query_ball_point(x, R_BOND)
    nb = [[j for j in l if j != i] for i, l in enumerate(nb)]
    deg = np.array([len(l) for l in nb]); is_c = c == 0
    ok3 = is_c & (deg == 3) & np.array([all(is_c[j] for j in l) for l in nb])
    good = ok3 & np.array([all(ok3[j] for j in l) for l in nb])
    si = x[c == 1]; edge = x[(deg < 3)]
    if len(si): good &= cKDTree(si).query(x)[0] > R_SI
    if len(edge): good &= cKDTree(edge).query(x)[0] > R_EDGE
    good &= field_mask(t + 1, x) & field_mask(t + 2, x)
    idx = np.where(good)[0]; n += len(idx); per_frame.append(int(len(idx)))
    t1, t2 = cKDTree(R[t + 1]), cKDTree(R[t + 2])
    d1 = t1.query(x)[0]; d2 = t2.query(x)[0]; seen = (d1 < R_MATCH) & (d2 < R_MATCH)
    gone = np.where(~seen)[0]; tg = cKDTree(x[gone]) if len(gone) else None  # every atom of frame t not found again
    for i in idx[~seen[idx]]:
        lost = int((d1[i] > R_MATCH) & (d2[i] > R_MATCH)); nb_seen = int(sum(seen[j] for j in nb[i]))
        alone = len(tg.query_ball_point(x[i], R_ISO)) == 1  # no other atom lost nearby (rows/patches = finder artifact)
        if lost: raw.append(dict(t=t, x=x[i].round(2).tolist(), nb_seen=nb_seen, alone=alone))
        if lost and nb_seen == 3 and alone:  # isolated single vacancy: neighbours still there in t+1 and t+2
            events.append(dict(t=t, x=x[i].round(2).tolist()))
print(f"pristine C exposures n = {n} ({np.mean(per_frame):.0f} per frame); lost atoms {len(raw)} "
      f"(nb_seen counts {np.bincount([r['nb_seen'] for r in raw], minlength=4).tolist()}); isolated vacancies k = {len(events)}")
for e in events: print(e)
json.dump(dict(n=n, k=len(events), per_frame=per_frame, events=events, n_lost_any=len(raw),
               params=dict(R_BOND=R_BOND, R_SI=R_SI, R_EDGE=R_EDGE, R_MATCH=R_MATCH, MARGIN=MARGIN, R_ISO=R_ISO)),
          open("pristine_sputter.json", "w"), indent=1)

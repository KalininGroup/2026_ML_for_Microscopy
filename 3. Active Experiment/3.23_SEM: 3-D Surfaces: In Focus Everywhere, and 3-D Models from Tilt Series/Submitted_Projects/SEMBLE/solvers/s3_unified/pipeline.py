"""Reconstruction from a data folder (images, meta.json, roma/): shared by run_all.py and solution.py."""
import json
from pathlib import Path
import numpy as np, cv2
from scipy.spatial import cKDTree
from fuse import fuse
from surface import surface, explained
from cloud_spheres import cloud_spheres
from image_spheres import image_spheres
from cams import load_series

K_VOTE, PX_VOTE, VOTES = 0.75, 1.7, 2           # fusion: vote cell = min(0.75 tau, 1.7 pixels), a point needs 2 agreeing pairs
ROUND_MIN = 0.06                               # shape check: near-perfect circles must cover >= 6 % of a view (median)
IMG_MIN, IMG_EXPLAIN = 8, 0.50                 # gate for the image sphere model
CLOUD_EXPLAIN = 0.70                           # gate for the cloud sphere fill (after the shape check)
FILL_GRID, FILL_MARGIN, FILL_GAP = 0.5, 1.25, 1.25   # fill visibility grid / depth margin / min distance to cloud (x tau)


def reconstruct(data, roma="roma", maxdt=10):
    data = Path(data)
    meta = json.load(open(data / "meta.json"))
    tau, roi = meta["tau_nm"] * 1e-3, meta["roi_size_um"]
    log = {"tau_um": tau, "roi_um": roi, "instrument_s": meta.get("total_clock_s")}

    k_vote = min(K_VOTE, PX_VOTE * meta["pixel_um"] / tau)
    log["vote_cell_tau"] = round(k_vote, 3)
    P = fuse(data, tau, k_vote=k_vote, min_votes=VOTES, roma=roma, maxdt=maxdt)
    log["cloud_points"] = len(P)


    _, _, imgs = load_series(data)
    cover = []
    for img in imgs:
        c = cv2.HoughCircles(cv2.GaussianBlur(img, (0, 0), 1.0), cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=10, param1=200, param2=0.85, minRadius=6, maxRadius=80)   # only near-perfect circles count
        c = c[0] if c is not None else np.zeros((0, 3))
        cover.append((np.pi * c[:, 2] ** 2).sum() / img.size)
    log["circle_cover"] = round(float(np.median(cover)), 3)
    mode, sph, z0, M, ei = "cloud", None, None, P, (0.0, 0.0)
    log["image_spheres"] = 0
    if log["circle_cover"] < ROUND_MIN:
        mode = "cloud (no round shapes, sphere fit skipped)"
    else:
        si, zi, sup = image_spheres(data)
        ei = explained(P, si, zi, tau) if si is not None else (0.0, 0.0)
        log["image_spheres"], log["image_explains"] = 0 if si is None else len(si), ei[1]
        if si is not None and len(si) >= IMG_MIN and ei[1] >= IMG_EXPLAIN:
            mode, sph, z0 = "image spheres", si, zi
            M = surface(si, zi, roi, tau)
        else:
            sc, zc = cloud_spheres(P, tau, roi)
            ec = explained(P, sc, zc, tau)
            log["cloud_spheres"], log["cloud_explains"] = len(sc), ec[0]
            if len(sc) and ec[0] >= CLOUD_EXPLAIN:
                mode, sph, z0 = "cloud + sphere fill", sc, zc
                S = surface(sc, zc, roi, tau, occluders=P, grid=FILL_GRID, margin=FILL_MARGIN)
                M = np.concatenate([P, S[cKDTree(P).query(S, workers=-1)[0] > FILL_GAP * tau]])
    log["mode"] = mode
    return M, log, P, sph, z0

"""Particle-vs-structure ranking of survey candidates (offline proposal, validated on hunt_runs/latest_survey.npz).

Problem seen live: the loose particle (a small, round, isolated bright dot, ~10 um at 100x) was down-ranked as a
"repeated size" while a noise blob next to a fiducial cross ranked first. Pads, die edges, lines and fiducials are
parts of LARGE connected bright structures; the particle is a compact component on its own with a clean dark
surround. This module re-scores every candidate from the image itself:

    score = contrast * isolation * roundness * compactness * size

* contrast   : matched-filter SNR of the core (Gaussian-ish smoothed residual / its noise), saturating.
* compactness: the connected bright component (smoothed z > 3) that holds the candidate must be about the size of
               the blob; a component much larger (pad, line, die edge, cross) -> strong penalty.
* isolation  : the surrounding annulus must be flat in EVERY angular sector (a line or edge passing nearby lights
               one sector) and no large structure may lie within a few diameters.
* roundness  : component aspect ratio and fill (rotated squares have fill ~0.5, lines are elongated).

Usage from the solver, after merge_candidates (frames/metas = the survey frames and their readouts):

    from proposals.rank_real import rescore_merged
    merged = rescore_merged(merged, frames_by_stage)    # frames_by_stage: {(fx, fy): img}
or, standalone from raw frames:
    ranked = rank_candidates(frames, metas, Jn)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hunt_particle_find import block_background, box_blur, label, stage_delta  # noqa: E402


def _prep(img, block=64):
    """Smoothed residual (two box blurs r=2 ~ Gaussian sigma 2.4 px), its robust noise, bright labels."""
    a = np.asarray(img, np.float64)
    bg = block_background(box_blur(a, 1), block)
    s = box_blur(box_blur(a - bg, 2), 2)
    sig = max(1.4826 * float(np.median(np.abs(s - np.median(s)))), 1e-9)
    z = s / sig
    lab, n = label(z > 3.0)
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    areas[0] = 0
    return dict(z=z, lab=lab, areas=areas, shape=a.shape, raw=box_blur(a, 1))


def _hull_area(xs, ys):
    """Convex hull area (monotone chain) of a pixel set, pixels as unit squares."""
    d = np.array([[-.5, -.5], [-.5, .5], [.5, -.5], [.5, .5]])
    pts = (np.stack([xs, ys], 1)[:, None, :] + d[None]).reshape(-1, 2)
    pts = np.unique(pts, axis=0)                      # lexicographic order (x, then y)
    if len(pts) < 3:
        return float(len(xs))

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    pl = [tuple(p) for p in pts]
    hull = np.array(half(pl)[:-1] + half(pl[::-1])[:-1], float)
    x, y = hull[:, 0], hull[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def local_shape(raw, u, v, r, sgn=1.0):
    """Step-robust shape of the object at (u, v) on the lightly smoothed RAW image (no tile background, which
    leaves ramps next to die edges / pads: offline seeds 4, 5, 8, 9, 12, 15 lost the particle to them).

    Local floor = 20th percentile of the ring 1.6r+3 .. 3r+8; contrast c = core peak - floor. The object is the
    connected component above floor + 0.5 c holding the core. Returns dict(sol = area / convex-hull area: a round
    particle 0.8-0.95, an X / + fiducial 0.3-0.55 at survey pixels; area, aspect, fill; nb = fraction of ring pixels
    brighter than floor + 0.6 c, i.e. a neighbour about as bright as the object; c)."""
    h, w = raw.shape
    R = int(math.ceil(3 * r + 8))
    x0, x1, y0, y1 = max(0, int(u) - R), min(w, int(u) + R + 1), max(0, int(v) - R), min(h, int(v) + R + 1)
    p = sgn * raw[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(xx - u, yy - v)
    core = rr <= max(0.7 * r, 1.5)
    ring = (rr >= 1.6 * r + 3) & (rr <= 3 * r + 8)
    if not core.any() or ring.sum() < 8:
        return None
    floor = float(np.percentile(p[ring], 20))
    c = float(p[core].max()) - floor
    if c <= 0:
        return None
    m = p > floor + 0.5 * c
    lab, _ = label(m)
    cl = lab[core & m]
    if cl.size == 0:
        return None
    sel = lab == int(np.bincount(cl).argmax())
    ys, xs = np.nonzero(sel)
    A = float(ys.size)
    out = dict(c=c, area=A, sol=A / max(_hull_area(xs.astype(float), ys.astype(float)), 1.0),
               nb=float((p[ring & ~sel] > floor + 0.6 * c).sum() / ring.sum()),
               touches=bool(sel[0].any() or sel[-1].any() or sel[:, 0].any() or sel[:, -1].any()))
    if ys.size >= 3:
        vx, vy, vxy = xs.var(), ys.var(), float(np.mean((xs - xs.mean()) * (ys - ys.mean())))
        tr, det = vx + vy, vx * vy - vxy ** 2
        disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
        out['aspect'] = math.sqrt((tr / 2 + disc) / max(tr / 2 - disc, 1e-9))
        out['fill'] = A / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1))
    else:
        out['aspect'], out['fill'] = 1.0, 0.78
    return out


def score_particle(img, cand, pixel=None, ctx=None):
    """Particle-likeness of one candidate (higher = more likely a loose particle). Adds diagnostic keys to ``cand``
    (rp_*) and returns the score. ``ctx`` = cache from a previous call on the same image (pass a dict to reuse)."""
    if ctx is None:
        ctx = {}
    if 'z' not in ctx:
        ctx.update(_prep(img))
    z, lab, areas = ctx['z'], ctx['lab'], ctx['areas']
    h, w = ctx['shape']
    u, v = float(cand['u']), float(cand['v'])
    sgn = 1.0 if cand.get('polarity', 'bright') == 'bright' else -1.0
    r = max(float(cand.get('diam_px', 4.0)) / 2.0, 2.0)
    R = int(math.ceil(3 * r + 8))
    x0, x1, y0, y1 = max(0, int(u) - R), min(w, int(u) + R + 1), max(0, int(v) - R), min(h, int(v) + R + 1)
    zz = sgn * z[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - u, yy - v
    rr = np.hypot(dx, dy)
    core = rr <= max(0.7 * r, 1.5)
    if not core.any():
        return 0.0
    zc = float(zz[core].max())
    # annulus flatness per sector (lines / edges / neighbours light one sector)
    ring = (rr >= 1.6 * r + 3) & (rr <= 3 * r + 8)
    ang = np.arctan2(dy, dx)
    sect = ((ang + math.pi) / (2 * math.pi) * 8).astype(int) % 8
    smax = 0.0
    for k in range(8):
        m = ring & (sect == k)
        if m.sum() >= 4:
            smax = max(smax, float(np.mean(np.abs(zz[m]))))
    # connected component holding the core (bright only; dark blobs use the core size)
    comp_area, aspect, fill, big_near = math.pi * r * r, 1.0, 0.78, 0
    if sgn > 0:
        cl = lab[y0:y1, x0:x1][core]
        cl = cl[cl > 0]
        if cl.size:
            L = int(np.bincount(cl).argmax())
            comp_area = float(areas[L])
            ys, xs = np.nonzero(lab == L) if comp_area < 4000 else (None, None)
            if ys is not None and ys.size >= 3:
                vx, vy, vxy = xs.var(), ys.var(), float(np.mean((xs - xs.mean()) * (ys - ys.mean())))
                tr, det = vx + vy, vx * vy - vxy ** 2
                disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
                aspect = math.sqrt((tr / 2 + disc) / max(tr / 2 - disc, 1e-9))
                fill = ys.size / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1))
            else:
                aspect, fill = 5.0, 0.2
        # large structures within ~6 diameters (excluding own component)
        win = lab[max(0, int(v) - 12 * int(r) - 20):int(v) + 12 * int(r) + 21,
                  max(0, int(u) - 12 * int(r) - 20):int(u) + 12 * int(r) + 21]
        ids = np.unique(win)
        own = int(np.bincount(cl).argmax()) if cl.size else -1
        big_near = int(sum(1 for i in ids if i > 0 and i != own and areas[i] > max(150.0, 8 * math.pi * r * r)))
    # angular uniformity inside the blob: a cross / X fiducial has bright arms and dark gaps (cv ~0.65-0.8 live),
    # a round particle is uniform (cv ~0.2), noise blobs ~0.3-0.45
    a = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    rad = 0.7 * r
    xs_ = np.clip(np.round(u + rad * np.cos(a)).astype(int), 0, w - 1)
    ys_ = np.clip(np.round(v + rad * np.sin(a)).astype(int), 0, h - 1)
    vals = sgn * z[ys_, xs_]
    cv = float(vals.std() / max(abs(vals.mean()), 1e-6))
    disk = math.pi * (r + 3) ** 2
    s_con = min(max(zc - 3.0, 0.0) / 20.0, 6.0)                           # contrast counts: the obvious one wins
    s_x = math.exp(-max(cv - 0.35, 0.0) / 0.15)                           # cross / X shaped: not a particle
    s_cmp = 1.0 / (1.0 + max(comp_area / disk - 1.5, 0.0))               # part of a larger structure
    s_iso = math.exp(-max(smax - 1.1, 0.0) / 1.2)   # pure noise: mean |z| ~ 0.8 / (1.0 + big_near)     # clean surround
    s_rnd = math.exp(-max(aspect - 1.4, 0.0) * 1.5) * min(max((fill - 0.45) / 0.25, 0.05), 1.0)
    s_size = min(r / 2.5, 1.0)                                           # < 5 px diameter: likely noise
    # step-robust second opinion (raw image, local floor): rescues a particle beside a die edge / pad whose tile
    # background leaves a ramp in the ring (s_iso) or joins it to the bright side (s_cmp, s_rnd); never raises an
    # object that has an equally bright neighbour (nb) or touches the window edge (part of a big structure)
    ls = local_shape(ctx['raw'], u, v, r, sgn)
    s_sol = 1.0
    if ls is not None:
        s_sol = float(np.clip((ls['sol'] - 0.45) / 0.25, 0.02, 1.0)) ** 2       # X / + fiducial: low solidity
        if ls['nb'] < 0.02 and not ls['touches']:
            s_iso = max(s_iso, 1.0)
            s_cmp = max(s_cmp, 1.0 / (1.0 + max(ls['area'] / disk - 1.5, 0.0)))
            s_rnd = max(s_rnd, math.exp(-max(ls['aspect'] - 1.4, 0.0) * 1.5)
                        * min(max((ls['fill'] - 0.45) / 0.25, 0.05), 1.0))
        cand.update(rp_sol=ls['sol'], rp_nb=ls['nb'], rp_touch=ls['touches'])
    score = s_con * s_cmp * s_iso * s_rnd * s_size * s_x * s_sol
    cand.update(rp_cv=cv, rp_zc=zc, rp_ring=smax, rp_comp=comp_area, rp_aspect=aspect, rp_fill=fill, rp_bignear=big_near,
                rp_score=score)
    return score


def rank_candidates(frames, metas, Jn, detect=None):
    """Detect, score and merge candidates of all survey frames. Returns list sorted by ``score`` (= particle score)
    with the detect_blobs_v2 keys plus sx, sy, fx, fy, frame_pixel, u, v, frame, seen."""
    if detect is None:
        from scan_detect import detect_blobs_v2 as detect
    Jn = np.asarray(Jn, float)
    allc = []
    for k, (img, ro) in enumerate(zip(frames, metas)):
        pix = float(ro['pixel'])
        fx, fy = float(ro['stage']['x']), float(ro['stage']['y'])
        h, w = np.asarray(img).shape
        ctx = {}
        for c in detect(img, pix):
            c['det_score'] = c.get('score', 0.0)
            c['score'] = score_particle(img, c, pix, ctx)
            dS = stage_delta(Jn, pix, (c['u'] - (w - 1) / 2, c['v'] - (h - 1) / 2))
            c.update(sx=fx + dS[0], sy=fy + dS[1], fx=fx, fy=fy, frame_pixel=pix, frame=k)
            allc.append(c)
    return merge_by_stage(allc)


def merge_by_stage(cands):
    """Merge detections of one object seen in overlapping frames (keeps the best-scoring view)."""
    out = []
    for c in sorted(cands, key=lambda c: -c['score']):
        for m in out:
            if math.hypot(c['sx'] - m['sx'], c['sy'] - m['sy']) < max(0.75 * max(c['diam_m'], m['diam_m']), 8e-6):
                m['seen'] += 1
                break
        else:
            out.append(dict(c, seen=1))
    for m in out:   # seen twice: real object, not noise
        m['score'] *= 1.0 + 0.2 * min(m['seen'] - 1, 2)
    out.sort(key=lambda c: -c['score'])
    return out


def rescore_merged(merged, frames_by_stage):
    """Re-score already merged solver candidates in place. ``frames_by_stage``: {(fx, fy): img} of the survey
    frames (keys = the frame stage stored in each candidate). Candidates without a frame keep score 0."""
    ctxs = {}
    for c in merged:
        key = (c.get('fx'), c.get('fy'))
        img = frames_by_stage.get(key)
        if img is None:
            c['score'] = 0.0
            continue
        ctx = ctxs.setdefault(key, {})
        c['det_score'] = c.get('det_score', c.get('score', 0.0))
        c['score'] = score_particle(img, c, c.get('frame_pixel'), ctx) * (1.0 + 0.2 * min(c.get('seen', 1) - 1, 2))
    merged.sort(key=lambda c: -c['score'])
    return merged

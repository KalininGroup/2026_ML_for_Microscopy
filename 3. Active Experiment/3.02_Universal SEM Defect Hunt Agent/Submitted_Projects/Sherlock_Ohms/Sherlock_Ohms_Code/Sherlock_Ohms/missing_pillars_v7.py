# SPDX-License-Identifier: CECILL-B
"""Missing pillars V7: matched-filter overview detection, single-frame subpixel centring.

Practice by default. A scored run needs BOTH --scored and --submit plus typed identity confirmation.

Modes
    --mode conservative  overview (1 frame, 9 us) -> zoom (1 frame, 6 us) -> move to centre -> verification
                         frame (repeat correction once if needed) -> submit. Escalates to a lens survey and a
                         V6-style tile search with early stopping when the overview is not convincing.
    --mode aggressive    overview (1 frame, 6 us; a 2nd only if needed) -> zoom (1 frame, 6 us) -> move to centre ->
                         submit. A verification frame is taken only if the measurement is marginal.
                         Any failed confidence test escalates to the conservative steps.
    --check-account      read-only: operator, team, challenge status, attempts, scoring. Starts nothing.
    --replay PATH        offline analysis of a saved run folder or ZIP. No network.
    --sandbox            unscored rehearsal of the full sequence on the practice specimen. Never submits.

The retry helper is adapted from the organizers' semtwin-hackathon/examples/04_solve_find_particle.py
(Diogo Aguiam and Joana Santos). lens_disk() is unchanged from missing_pillars_v6.py.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from getpass import getpass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

DEFAULT_URL = "https://virtual-sem-hackathon.bracara-photonics.com"
PRACTICE_ID = "try-hunt-patch-etched"
RUNS_DIR = Path(__file__).resolve().parents[2] / "hunt_runs" / "missing_pillars"   # run folders (was the current dir)
SCORED_ID = "hunt-patch-etched"

SETTLE_S = 0.05         # short wait after the final move (reads back the stage position before submitting)
MARGIN_S = 0.05         # acquire() default margin
PROBE_S = 0.02          # probe wait that reads frameTime / frame counter / progress after a change
OVERVIEW_MAG = 200
ZOOM_FILL = 0.33        # square side as a fraction of the horizontal field width at the zoom magnification

# Confidence thresholds (calibrated offline, see benchmark_missing_pillars_v7.py).
OV_Z_MIN = 6.5          # matched-filter z of the best dark square inside the lens
OV_RATIO_MIN = 1.5      # best z / best non-overlapping z elsewhere (lens centre zone excluded)
OV_EDGE_MIN = 0.3       # every side darker inside than outside (weak, single strips are noisy) ...
OV_EDGE_MEAN = 1.8      # ... and clearly on average
OV_SQ_MARGIN = -0.015   # square-template fit not worse than disk-template fit
ZOOM_Z_MIN = 10.0
ZOOM_RATIO_MIN = 1.5
ZOOM_SQ_MARGIN = 0.01   # at zoom the SNR is high: the patch must look like a square, not a disk
EDGE_SNR_MIN = 3.0
SQUARE_ASPECT_MAX = 0.06
EDGE_BOW_MAX = 0.02     # straight edges: middle strips vs end strips, fraction of the side (disk ~0.05)


# ----------------------------------------------------------------------------------------------
# Image processing (pure functions, used live, in --replay and by the benchmark)
# ----------------------------------------------------------------------------------------------
def block_factor(im):
    """2 when the server sent a reduced-resolution frame expanded into 2x2 blocks, else 1."""
    a = np.asarray(im)
    if a.shape[0] % 2 == 0 and a.shape[1] % 2 == 0:
        if np.mean(a[:, 0::2] == a[:, 1::2]) > .98 and np.mean(a[0::2] == a[1::2]) > .98:
            return 2
    return 1


def bin2(a):
    a = np.asarray(a, float)
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def lens_disk(im):
    """Fit a complete bright disk, rejecting clipped arcs, pads and particles (unchanged from V6)."""
    a = ndi.gaussian_filter(im.astype(float), 4)[::2, ::2]
    h, w = a.shape
    low, high = np.percentile(a, [25, 98])
    best = None
    for level in (.5, .35, .65):
        mask = a > low + level * (high - low)
        labels, _ = ndi.label(mask)
        for idx, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
            dx, dy = xs.stop - xs.start, ys.stop - ys.start
            if min(dx, dy) < .16 * h or min(dx, dy) < .88 * max(dx, dy):
                continue
            if min(xs.start, ys.start, w - xs.stop, h - ys.stop) < 2:
                continue
            part = ndi.binary_fill_holes(labels[ys, xs] == idx)
            yy, xx = np.nonzero(part & ~ndi.binary_erosion(part))
            u, v, c = np.linalg.lstsq(np.c_[2 * xx, 2 * yy, np.ones(len(xx))], xx ** 2 + yy ** 2, rcond=None)[0]
            radius = np.sqrt(max(0, c + u * u + v * v))
            if radius < 1:
                continue
            residual = np.percentile(abs(np.hypot(xx - u, yy - v) - radius), 90) / radius
            if residual > .065 or abs(part.sum() / (np.pi * radius ** 2) - 1) > .1:
                continue
            u += xs.start
            v += ys.start
            t = np.linspace(0, 2 * np.pi, 180, endpoint=False)

            def ring(scale):
                return ndi.map_coordinates(a, [v + radius * scale * np.sin(t), u + radius * scale * np.cos(t)],
                                           order=1, mode="nearest")
            if np.mean(ring(.90) > ring(1.05)) < .85:
                continue
            result = (radius * (1 - residual), float(2 * u), float(2 * v), float(2 * radius))
            if best is None or result > best:
                best = result
    return best[1:] if best else None


def project_disk(shape, ro, lens):
    """Lens (stage x, y, radius in m) -> (u, v, r) in pixels of a frame with read-outs ro."""
    x, y, r = lens
    px = ro["pixel"]
    return ((ro["stage"]["x"] - x) / px + shape[1] / 2, (ro["stage"]["y"] - y) / px + shape[0] / 2, r / px)


def px_to_stage(shape, ro, u, v):
    """Pixel (u, v) -> stage position that centres it. Same convention as V6 (accepted by the server)."""
    px = ro["pixel"]
    return ro["stage"]["x"] - (u - shape[1] / 2) * px, ro["stage"]["y"] - (v - shape[0] / 2) * px


def _integral(a):
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s


def _boxes(s, n):
    return s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]


def noise_sigma(a, mask=None):
    d = (a[:, 1:] - a[:, :-1])
    if mask is not None:
        d = d[mask[:, 1:] & mask[:, :-1]]
    d = d.ravel()
    if d.size < 50:
        return float(np.std(a)) + 1e-9
    return float(1.4826 * np.median(abs(d - np.median(d))) / np.sqrt(2)) + 1e-9


def _side_contrast(a, sigma, x, y, n):
    """z of (outside - inside) across each of the 4 sides, using strips 0.25n deep along the middle 70%."""
    h, w = a.shape
    d, half, L = max(2, int(round(.25 * n))), n / 2, max(2, int(round(.35 * n)))
    out = []
    yi, xi = int(round(y)), int(round(x))
    for axis, sign in ((1, -1), (1, 1), (0, -1), (0, 1)):
        if axis == 1:   # vertical side, strips vary in x
            e = int(round(x + sign * half))
            rows = slice(max(0, yi - L), min(h, yi + L))
            inn = a[rows, max(0, e - d):e] if sign > 0 else a[rows, e:min(w, e + d)]
            outs = a[rows, e:min(w, e + d)] if sign > 0 else a[rows, max(0, e - d):e]
        else:
            e = int(round(y + sign * half))
            cols = slice(max(0, xi - L), min(w, xi + L))
            inn = a[max(0, e - d):e, cols] if sign > 0 else a[e:min(h, e + d), cols]
            outs = a[e:min(h, e + d), cols] if sign > 0 else a[max(0, e - d):e, cols]
        if inn.size < 4 or outs.size < 4:
            out.append(-99.)
            continue
        out.append(float((outs.mean() - inn.mean()) / (sigma * np.sqrt(1 / inn.size + 1 / outs.size))))
    return out


def _shape_scores(sm, x, y, side, blur):
    """Correlation of the dark patch with square versus disk templates (adapted from V6)."""
    yy, xx = np.mgrid[-40:41, -40:41] / 50.
    patch = ndi.map_coordinates(sm, [y + yy * side, x + xx * side], order=1, mode="nearest")
    sig = patch.mean() - patch
    sig /= max(sig.std(), 1e-9)
    cheb, eucl = np.maximum(abs(xx), abs(yy)), np.hypot(xx, yy)
    best = {}
    for name, dist in (("square", cheb), ("disk", eucl)):
        vals = []
        for r in np.arange(.38, .671, .02):
            t = ndi.gaussian_filter((dist <= r + 1e-7).astype(float), max(.5, blur * 50 / side))
            vals.append((sig * t).mean() / max(t.std(), 1e-9))
        best[name] = float(max(vals))
    return best["square"], best["disk"]


def find_dark_square(im, disk=None, expected=None, near=None, near_radius=None, row0=0):
    """Matched-filter search for a dark axis-aligned square.

    disk: (u, v, r) lens circle in pixels of im (overview/survey). The square must lie inside it.
    expected: expected side in pixels (zoom frames). near/near_radius: search window centre/radius [px].
    Returns a dict (always) with 'ok' and the evidence used for the decision.
    """
    t0 = time.perf_counter()
    raw = np.asarray(im, float)
    k = 2                                    # work at half resolution: fast, and exact for 2x2-block frames
    a = bin2(raw)
    h, w = a.shape
    yy, xx = np.mgrid[:h, :w]
    if disk is not None:
        cu, cv, cr = disk[0] / k, disk[1] / k, disk[2] / k
        rr = np.hypot(xx - cu + .5, yy - cv + .5)
        mask = rr < .97 * cr
        lo, hi = max(5., .07 * cr), .45 * cr
    else:
        mask = np.ones_like(a, bool)
        cr = None
        lo, hi = (8., min(h, w) / 2.2) if expected is None else (.72 * expected / k, 1.38 * expected / k)
    hi = min(hi, min(h, w) / 2.3)
    if row0:                                 # rows above the scan seam come from a newer frame
        mask[:int(np.ceil(row0 / k)) + 1] = False
    if hi <= lo or mask.sum() < 200:
        return dict(ok=False, reason="search region too small", t_proc=time.perf_counter() - t0)
    sigma = noise_sigma(a, ndi.binary_erosion(mask, iterations=3) if disk is not None else None)
    m = mask.astype(float)
    sa, sm_ = _integral(a * m), _integral(m)
    sizes = np.unique(np.round(np.geomspace(lo, hi, 18)).astype(int))
    if near is not None:
        nu, nv, nr = near[0] / k, near[1] / k, (near_radius or min(h, w) / 3) / k
    maps = []
    for n in sizes:
        g = max(2, int(round(.4 * n)))
        N = n + 2 * g
        if N >= min(h, w):
            continue
        bi, ci = _boxes(sa, n), _boxes(sm_, n)
        bo, co = _boxes(sa, N), _boxes(sm_, N)
        H2, W2 = h - N + 1, w - N + 1
        bi, ci = bi[g:g + H2, g:g + W2], ci[g:g + H2, g:g + W2]
        ring_c = co - ci
        with np.errstate(invalid="ignore", divide="ignore"):
            contrast = (bo - bi) / ring_c - bi / ci
            z = contrast / (sigma * np.sqrt(1 / ci + 1 / ring_c))
        valid = (ci >= .98 * n * n) & (ring_c >= .5 * (N * N - n * n))
        cy, cx = np.mgrid[:H2, :W2] + (N - 1) / 2.
        if near is not None:
            valid &= np.hypot(cx - nu, cy - nv) <= nr
        z = np.where(valid, z, -np.inf)
        if not np.isfinite(z).any():
            continue
        maps.append([n, N, z.copy(), cx, cy])
    if not maps:
        return dict(ok=False, reason="no valid positions", t_proc=time.perf_counter() - t0)
    # Top non-overlapping peaks across all sizes (non-maximum suppression).
    peaks = []
    for _ in range(5):
        cand = [(float(zm.max()), i) for i, (nn, NN, zm, cx, cy) in enumerate(maps) if np.isfinite(zm).any()]
        if not cand:
            break
        zbest, i = max(cand)
        n, N, zmap, cx, cy = maps[i]
        p, q = np.unravel_index(int(np.argmax(zmap)), zmap.shape)
        dx = dy = 0.
        if 0 < q < zmap.shape[1] - 1 and np.isfinite(zmap[p, q - 1:q + 2]).all():
            l, c, r = zmap[p, q - 1:q + 2]
            dx = float(np.clip(.5 * (l - r) / (l - 2 * c + r - 1e-12), -.5, .5))
        if 0 < p < zmap.shape[0] - 1 and np.isfinite(zmap[p - 1:p + 2, q]).all():
            l, c, r = zmap[p - 1:p + 2, q]
            dy = float(np.clip(.5 * (l - r) / (l - 2 * c + r - 1e-12), -.5, .5))
        bx, by = q + (N - 1) / 2. + dx, p + (N - 1) / 2. + dy
        # The metalens has a dark central zone: a known lens feature, judged separately.
        central = disk is not None and np.hypot(bx - cu, by - cv) < .1 * cr + .25 * n
        peaks.append(dict(z=zbest, n=int(n), bx=bx, by=by, central=bool(central)))
        for entry in maps:
            nn, zm, ex, ey = entry[0], entry[2], entry[3], entry[4]
            zm[(abs(ex - bx) < .5 * (n + nn)) & (abs(ey - by) < .5 * (n + nn))] = -np.inf
    floor = 3.0                                   # z of pure noise peaks is ~3-5; avoids division blow-up

    def evaluate(pk, others, strict):
        z2 = max([o["z"] for o in others] + [floor])
        edges = _side_contrast(a, sigma, pk["bx"], pk["by"], pk["n"])
        sq, dk = _shape_scores(ndi.gaussian_filter(a, 1.0), pk["bx"], pk["by"], pk["n"], 1.0)
        ratio = pk["z"] / z2
        if expected is None:
            checks = dict(z=pk["z"] >= OV_Z_MIN, ratio=ratio >= OV_RATIO_MIN,
                          edges=min(edges) >= OV_EDGE_MIN and np.mean(edges) >= OV_EDGE_MEAN,
                          square_vs_disk=sq - dk >= (.03 if strict else OV_SQ_MARGIN))
        else:
            checks = dict(z=pk["z"] >= ZOOM_Z_MIN, ratio=ratio >= ZOOM_RATIO_MIN,
                          edges=min(edges) >= 3.0, square_vs_disk=sq - dk >= ZOOM_SQ_MARGIN)
        out = dict(ok=all(checks.values()), checks=checks, z=pk["z"], z2=z2, ratio=float(ratio),
                   u=(pk["bx"] + .5) * k - .5, v=(pk["by"] + .5) * k - .5, side=float(pk["n"] * k),
                   edges_z=edges, square=sq, disk=dk, central=pk["central"], sigma=sigma)
        if not out["ok"]:
            out["reason"] = "failed: " + ",".join(key for key, val in checks.items() if not val)
        return out
    plain = [p for p in peaks if not p["central"]]
    centre = [p for p in peaks if p["central"]]
    res = None
    if plain:
        res = evaluate(plain[0], plain[1:], strict=False)
    if (res is None or not res["ok"]) and centre:
        alt = evaluate(centre[0], plain, strict=True)        # a defect on the lens centre needs a clear square
        if alt["ok"] or res is None:
            res = alt
    res["peaks"] = [(round(p["z"], 2), int(p["n"] * k), p["central"]) for p in peaks]
    res["t_proc"] = time.perf_counter() - t0
    return res


def _edge_position(prof, lo_frac=.05):
    """Inside-first profile (dark -> bright). Step fit, then half-level crossing for subpixel position."""
    L = len(prof)
    c = np.concatenate([[0.], np.cumsum(prof)])
    k = np.arange(max(2, int(lo_frac * L)), L - max(2, int(lo_frac * L)))
    m_in, m_out = c[k] / k, (c[-1] - c[k]) / (L - k)
    score = k * (L - k) * (m_out - m_in) ** 2 * (m_out > m_in)
    kk = int(k[np.argmax(score)])
    g = max(1, int(.04 * L))
    lo, hi = np.median(prof[:max(1, kk - g)]), np.median(prof[min(L - 1, kk + g):])
    resid = np.concatenate([prof[:kk] - prof[:kk].mean(), prof[kk:] - prof[kk:].mean()])
    snr = float((hi - lo) / max(resid.std(), 1e-9) * np.sqrt(min(kk, L - kk)) / 4)
    s = ndi.gaussian_filter1d(prof, max(1., .012 * L))
    level = (lo + hi) / 2
    j = np.flatnonzero((s[:-1] <= level) & (s[1:] > level))
    pos = kk - .5
    if j.size:
        j = j[np.argmin(abs(j + .5 - pos))]
        if abs(j + .5 - pos) <= .06 * L:
            pos = j + (level - s[j]) / (s[j + 1] - s[j])
    return float(pos), float(hi - lo), snr


def fit_edges(im, u, v, side, strips=6, row0=0):
    """Subpixel fit of the 4 edges of a dark square near (u, v) with approximate side [px].

    Returns dict with centre (u, v), widths, per-edge SNR and a 1-sigma centre uncertainty [px].
    Raises RuntimeError when the square is clipped or an edge is weak/inconsistent.
    """
    a = np.asarray(im, float)
    res = {}
    for name, field, cross, along, sign in (("left", a, u, v, -1), ("right", a, u, v, 1),
                                            ("top", a.T, v, u, -1), ("bottom", a.T, v, u, 1)):
        hw = int(.22 * side)
        nominal = int(round(cross + sign * side / 2))
        idx = np.arange(nominal - hw, nominal + hw + 1)
        r0, r1 = int(round(along - .35 * side)), int(round(along + .35 * side))
        if idx.min() < 0 or idx.max() >= field.shape[1] or r0 < 0 or r1 > field.shape[0]:
            raise RuntimeError("square clipped by the frame")
        first_row = r0 if name in ("left", "right") else idx.min()
        if first_row < row0:
            raise RuntimeError(f"{name} edge window reaches the scan seam (row {row0})")
        band = field[r0:r1, idx]
        if sign < 0:
            band, idx = band[:, ::-1], idx[::-1]
        pos, contrast, snr = _edge_position(band.mean(0))
        if contrast <= 0 or snr < EDGE_SNR_MIN:
            raise RuntimeError(f"weak {name} edge (snr {snr:.1f})")
        sub = []
        for part in np.array_split(band, strips):
            p2, c2, _ = _edge_position(part.mean(0))
            sub.append(p2 if c2 > 0 and abs(p2 - pos) < .12 * len(idx) else np.nan)
        sub = np.array(sub)
        good = sub[np.isfinite(sub)]
        spread = float(np.std(good) / np.sqrt(len(good))) if len(good) >= 3 else 1.0
        # Bow: a straight side has middle and end strips at the same depth; a disk bulges in the middle.
        mid, ends = sub[[strips // 2 - 1, strips // 2]], sub[[0, strips - 1]]
        bow = float(np.nanmean(mid) - np.nanmean(ends)) / side if np.isfinite(mid).any() and np.isfinite(ends).any() else 1.0
        coord = idx[0] + (pos if sign > 0 else -pos)
        res[name] = (float(coord), snr, spread, bow)
    l, r, t, b = (res[k][0] for k in ("left", "right", "top", "bottom"))
    wx, wy = r - l, b - t
    if min(wx, wy) < 15 or abs(wx - wy) > SQUARE_ASPECT_MAX * (wx + wy) / 2:
        raise RuntimeError(f"edges disagree on square size ({wx:.1f} x {wy:.1f} px)")
    bows = [res[k][3] for k in ("left", "right", "top", "bottom")]
    if np.median(bows) > EDGE_BOW_MAX or sorted(bows)[2] > 2 * EDGE_BOW_MAX:
        raise RuntimeError("edges are curved (bow %s): not a square" % np.round(bows, 3))
    su = .5 * np.hypot(res["left"][2], res["right"][2])
    sv = .5 * np.hypot(res["top"][2], res["bottom"][2])
    return dict(u=(l + r) / 2, v=(t + b) / 2, wx=wx, wy=wy, side=(wx + wy) / 2, edges=[l, r, t, b],
                snr=[res[k][1] for k in ("left", "right", "top", "bottom")], sigma_px=float(np.hypot(su, sv)),
                bows=bows)


def measure_zoom(im, ro, expected_side_m, near_uv=None):
    """Detect the square in a zoom frame and return its stage-coordinate centre (or raise)."""
    px = ro["pixel"]
    h, w = im.shape
    near = near_uv or (w / 2, h / 2)
    row0 = int(ro.get("_row0", 0))
    det = find_dark_square(im, expected=expected_side_m / px, near=near, near_radius=.3 * w, row0=row0)
    if not det["ok"]:
        raise RuntimeError("zoom: square not confirmed (%s, z %.1f, ratio %.2f)" %
                           (det.get("reason"), det.get("z", 0), det.get("ratio", 0)))
    fit = fit_edges(im, det["u"], det["v"], det["side"], row0=row0)
    if abs(fit["side"] * px / expected_side_m - 1) > .25:
        raise RuntimeError("zoom: size %.1f um inconsistent with %.1f um" % (fit["side"] * px * 1e6, expected_side_m * 1e6))
    x, y = px_to_stage(im.shape, ro, fit["u"], fit["v"])
    return dict(x=x, y=y, side_m=fit["side"] * px, sigma_m=fit["sigma_px"] * px, det=det, fit=fit)


# ----------------------------------------------------------------------------------------------
# Network / account helpers
# ----------------------------------------------------------------------------------------------
def get_key(prompt_key):
    if not prompt_key and os.getenv("SEMTWIN_KEY"):
        return os.environ["SEMTWIN_KEY"].strip()
    return getpass("API key (input hidden): ").strip()


def make_client(prompt_key=False):
    from semtwin import Client, TwinError

    class PatientClient(Client):
        """Retry 503 / 429 on reads and control writes. Never retries start or submit."""
        requests = 0

        def request(self, method, path, **kwargs):
            for attempt in range(4):
                try:
                    PatientClient.requests += 1
                    return super().request(method, path, **kwargs)
                except TwinError as error:
                    if path.endswith("/submit") or path.endswith("/start"):
                        raise
                    retryable = error.status == 503 or (error.status == 429 and error.retry_after)
                    if not retryable or attempt == 3:
                        raise
                    delay = min(error.retry_after or 3, 30)
                    print(f"Server returned {error.code}. Retrying in {delay} s.")
                    time.sleep(delay)

    return PatientClient(DEFAULT_URL, get_key(prompt_key), timeout=120)


def check_account(client, save=True):
    """Read-only report. Does not start or resume any run."""
    me = client.me()
    print("Operator:", me.get("operator"), "| Team:", me.get("team"), "| Kind:", me.get("kind"))
    for k, v in me.items():
        if k not in ("operator", "team", "kind") and "key" not in k.lower():
            print(f"  {k}: {v}")
    report = dict(me={k: v for k, v in me.items() if "key" not in k.lower()}, challenges={})
    for cid in (SCORED_ID, PRACTICE_ID):
        try:
            ch = client.challenge(cid)
        except Exception as exc:
            print(f"\n{cid}: unavailable ({exc})")
            continue
        report["challenges"][cid] = ch
        print(f"\n== {cid}: {ch.get('title')}")
        print(f"  status: {ch.get('status')} | attempts_left: {ch.get('attempts_left')} | score: {ch.get('score')}")
        print(f"  clock: {ch.get('clock')} | budget: {ch.get('budget')}")
        fmt = ch.get("answer_format", {})
        print(f"  answer: {fmt.get('type')} fields={[f.get('name') for f in fmt.get('fields', [])]}")
        for key in ("tolerance", "tolerance_unit", "accepted_when", "limits"):
            if key in fmt:
                print(f"  {key}: {fmt[key]}")
        print("  scoring:", json.dumps(ch.get("scoring"), indent=None))
        print("  locked:", ", ".join(ch.get("locked", [])) or "none")
        print("  start controls:", ch.get("start", {}).get("controls", {}))
    try:
        board = client.leaderboard()
        report["leaderboard"] = board
    except Exception:
        pass
    if save:
        path = Path.cwd() / datetime.now().strftime("pillars_account_%Y%m%d_%H%M%S.json")
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf8")
        print("\nSaved (no credentials):", path)
    return report


def confirm_scored(client):
    """Identity and eligibility gate before a scored start. Returns True only after explicit confirmation."""
    me = client.me()
    ch = client.challenge(SCORED_ID)
    print("\n================ SCORED RUN ================")
    print("Operator:", me.get("operator"), "| Team:", me.get("team"))
    print("Challenge:", SCORED_ID, "| status:", ch.get("status"), "| attempts_left:", ch.get("attempts_left"),
          "| score:", ch.get("score"))
    print("Scoring:", json.dumps(ch.get("scoring")))
    if ch.get("attempts_left") == 0 or ch.get("status") not in ("available", "open"):
        print("This operator cannot start a scored Missing Pillars run. Nothing started.")
        return False
    if ch.get("status") == "open":
        print("WARNING: a scored run is already OPEN for this operator (its clock is running). V7 would resume it.")
        if input("Type RESUME to continue: ").strip() != "RESUME":
            return False
    typed = input(f"Type your operator name ({me.get('operator')}) to start the scored run: ").strip()
    if typed != str(me.get("operator")):
        print("Name did not match. Nothing started.")
        return False
    return True


# ----------------------------------------------------------------------------------------------
# Live run
# ----------------------------------------------------------------------------------------------
class Run:
    def __init__(self, s, client, folder, args):
        self.s, self.client, self.folder, self.args = s, client, folder, args
        self.t0 = time.perf_counter()
        self.log = dict(mode=args.mode, scored=bool(args.scored), frames=0, writes=0, milestones=[],
                        submission_sent=False)
        self.frames = {}          # name -> (image, readouts); written to disk after the verdict
        self.run_state = {}
        self.last_digest = None
        self.ft = None

    # ---- bookkeeping (in memory until after submission)
    def mark(self, label, ro=None, **extra):
        e = dict(step=label, local_s=round(time.perf_counter() - self.t0, 3),
                 instrument_t_s=(ro or {}).get("t"), requests=type(self.client).requests, **extra)
        self.log["milestones"].append(e)
        print(f"[{e['local_s']:7.2f} s | sim {e['instrument_t_s']}] {label}", flush=True)

    def write(self, **settings):
        self.log["writes"] += 1
        r = self.s.set(**settings)
        if r and (r.get("errors") or r.get("ok") is False):
            raise RuntimeError(f"control refused: {r.get('errors') or r}")
        return r

    def wait(self, seconds):
        rep = self.s.wait(min(60., max(.01, seconds)))
        if rep.get("run"):
            self.run_state = rep["run"]
        ro = rep["readouts"]
        if ro["scan"]["frozen"]:
            ro = self.unfreeze()
        return ro

    def unfreeze(self):
        print("Frozen scan detected. Trying to resume.")
        if "frozen" in self.schema:
            self.write(frozen=False)
        else:
            acts = [a if isinstance(a, str) else a.get("key", a.get("id", a.get("name")))
                    for a in self.actions]
            act = next((k for k in ("unfreeze", "resumeScan", "toggleFreeze", "freeze") if k in acts), None)
            if act:
                self.log["writes"] += 1
                self.s.act(act)
        ro = self.s.wait(.5)["readouts"]
        if ro["scan"]["frozen"]:
            raise RuntimeError("Scan frozen. Switch Freeze off in the viewer, then rerun (no restart needed).")
        return ro

    def _to_frame_end(self):
        """Wait until the frame that began at (or right after) the last change/fetch has just finished.

        Measured live: every control change restarts the scan frame, and image() returns every row as last
        scanned. Fetching later than the frame end puts the top rows of the NEXT frame (different brightness)
        into the image - a seam that broke edge fitting in the first V7 practice run. So: a 0.02 s probe reads
        the true frameTime, frame counter and progress, then one exact wait lands just after the frame end.
        """
        ro = self.wait(PROBE_S)
        ft, p, f = ro["frameTime"], ro["scan"]["progress"], ro["scan"]["frame"]
        fresh = p * ft <= PROBE_S + MARGIN_S + .05          # current frame began after the change/fetch
        target = f + 1 if fresh else f + 2
        ro = self.wait((1 - p) * ft + (0 if fresh else ft) + MARGIN_S)
        for _ in range(3):                                  # top up if the counter has not reached the target
            if ro["scan"]["frame"] >= target:
                break
            ro = self.wait((1 - ro["scan"]["progress"]) * ro["frameTime"] + MARGIN_S)
        else:
            raise RuntimeError("scan frame counter did not advance; check that the scan is LIVE")
        self.ft = ro["frameTime"]
        return ro

    def grab(self, name, n=1):
        """n complete frames scanned after the last control change (averaged). Probe + wait + image per frame."""
        imgs = []
        for i in range(n):
            ro = self._to_frame_end()
            for _ in range(2):
                im = self.s.image()
                d = hashlib.sha1(im.tobytes()).digest()
                if d != self.last_digest:
                    break
                ro = self._to_frame_end()
            else:
                raise RuntimeError("no fresh pixels; check that the scan is LIVE")
            self.last_digest = d
            self.log["frames"] += 1
            imgs.append(im)
        # Rows above the scan position belong to the next frame: analysis ignores them.
        ro = dict(ro, _row0=int(np.ceil(ro["scan"]["progress"] * imgs[-1].shape[0])) + 2)
        self.log.setdefault("seam_rows", {})[name] = ro["_row0"]
        if ro.get("touchAlarm"):
            raise RuntimeError("touch alarm active")
        if any(abs(ro["stage"].get(k, 0)) > 1e-5 for k in ("tilt", "rot")):
            raise RuntimeError("stage tilted or rotated")
        im = imgs[0].astype(np.float32) if n == 1 else np.mean(imgs, axis=0, dtype=np.float32)
        self.frames[name] = (im, ro)
        self.mark(name, ro)
        return im, ro

    def clamp(self, k, v):
        return float(np.clip(v, self.schema[k]["min"], self.schema[k]["max"]))

    def in_range(self, x, y):
        return all(abs(self.clamp(k, v) - v) < 1e-12 for k, v in (("stageX", x), ("stageY", y)))

    # ---- strategy
    def run(self):
        args, s = self.args, self.s
        sch = s.schema()
        self.schema = {c["key"]: c for c in sch["controls"]}
        self.actions = sch.get("actions", [])
        need = {"focus", "mag", "stageX", "stageY", "detector"}
        if need - self.schema.keys():
            raise RuntimeError(f"controls unavailable: {need - self.schema.keys()}")
        ro0 = s.readouts()
        self.mark("connected", ro0)
        aggressive = args.mode == "aggressive"
        # One long-dwell frame instead of an average of short frames: same shot-noise SNR and dose,
        # half the wait/image round trips (which are what a 'wall' challenge counts).
        d_ov = args.dwell_overview or (6.0 if aggressive else 9.0)
        d_zoom = args.dwell_zoom or 6.0
        self.dwell = ro0.get("dwell") or 1e-6
        self.ft = ro0["frameTime"]
        has_dwell = "dwell" in self.schema
        self.dwell_ov = self.clamp("dwell", d_ov * 1e-6) if has_dwell else self.dwell
        self.dwell_zoom = self.clamp("dwell", d_zoom * 1e-6) if has_dwell else self.dwell
        base = dict(tilt=0, rot=0, srot=0, bsX=0, bsY=0, reduced=False, tvScan=False)
        settings = {k: v for k, v in base.items() if k in self.schema}
        settings.update(detector="bse", mag=int(self.clamp("mag", OVERVIEW_MAG)), stageX=self.clamp("stageX", 0.),
                        stageY=self.clamp("stageY", 0.), focus=self.clamp("focus", ro0["stage"]["wd"]))
        if has_dwell:
            settings["dwell"] = self.dwell_ov
        if "hv" in self.schema:
            settings["hv"] = self.clamp("hv", 5000)
        self.write(**settings)                             # one write sets up the whole overview

        im, ro = self.grab("overview_0", n=1)
        disk = lens_disk(im)
        if disk is None:
            lens, disk, im, ro = self.find_lens_wide()
        lens = (*px_to_stage(im.shape, ro, disk[0], disk[1]), disk[2] * ro["pixel"])
        self.lens = lens
        det = find_dark_square(im, disk=disk, row0=ro.get("_row0", 0))
        self.mark("overview analysed", None, z=round(det.get("z", 0), 2), ratio=round(det.get("ratio", 0), 2),
                  ok=det["ok"], t_proc=round(det["t_proc"], 3))
        if not det["ok"] and aggressive:
            im2, ro2 = self.grab("overview_1", n=1)
            im = (im + im2) / 2
            ro2 = dict(ro2, _row0=max(ro.get("_row0", 0), ro2.get("_row0", 0)))
            self.frames["overview_avg"] = (im, ro2)
            det = find_dark_square(im, disk=disk, row0=ro2["_row0"])
            self.mark("overview re-analysed (2 frames)", None, z=round(det.get("z", 0), 2), ok=det["ok"])
        candidates = []
        if det["ok"]:
            x, y = px_to_stage(im.shape, ro, det["u"], det["v"])
            candidates.append(dict(x=x, y=y, side=det["side"] * ro["pixel"], source="overview", z=det["z"]))
        else:
            candidates = self.survey(lens)
        if not candidates:
            raise RuntimeError("No convincing dark square found. No answer sent.")

        for cand in candidates[:args.inspect]:
            try:
                result = self.confirm(cand, aggressive)
            except RuntimeError as exc:
                print(f"Candidate from {cand['source']} rejected: {exc}")
                continue
            return self.finish(result)
        raise RuntimeError("No candidate passed zoom confirmation. No answer sent.")

    def find_lens_wide(self):
        """V6 fallback: wider overlapping 100x views to recover a lens that is not in the 200x field."""
        for i, (dx, dy) in enumerate([(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]):
            self.write(stageX=self.clamp("stageX", dx * 550e-6), stageY=self.clamp("stageY", dy * 475e-6),
                       mag=int(self.clamp("mag", 100)))
            im, ro = self.grab(f"wide_{i}", n=1)
            disk = lens_disk(im)
            if disk:
                return None, disk, im, ro
        raise RuntimeError("No complete circular lens detected. No answer sent.")

    def survey(self, lens):
        """Escalation: one survey framed on the lens, then V6-style tiles with early stopping."""
        lx, ly, lr = lens
        hfw_target = 3.45 * lr
        base_mag = int(round(self.clamp("mag", .127 / hfw_target)))
        if not self.in_range(lx, ly):
            raise RuntimeError("lens centre beyond stage limits")
        self.write(stageX=lx, stageY=ly, mag=base_mag, **({"dwell": self.dwell_ov} if "dwell" in self.schema else {}))
        im, ro = self.grab("survey_full", n=1)
        det = find_dark_square(im, disk=project_disk(im.shape, ro, lens), row0=ro["_row0"])
        self.mark("survey_full analysed", None, z=round(det.get("z", 0), 2), ok=det["ok"])
        if det["ok"]:
            x, y = px_to_stage(im.shape, ro, det["u"], det["v"])
            return [dict(x=x, y=y, side=det["side"] * ro["pixel"], source="survey_full", z=det["z"])]
        weak = []
        if det.get("z", 0) > 0 and "u" in det:
            x, y = px_to_stage(im.shape, ro, det["u"], det["v"])
            weak.append(dict(x=x, y=y, side=det["side"] * ro["pixel"], source="survey_full(weak)", z=det["z"]))
        print("No convincing square in the lens survey. Scanning overlapping sections with early stopping.")
        order = [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]
        for i, (dx, dy) in enumerate(order):
            x0, y0 = self.clamp("stageX", lx + dx * .66 * lr), self.clamp("stageY", ly + dy * .66 * lr)
            self.write(stageX=x0, stageY=y0, mag=int(self.clamp("mag", base_mag * 2.55)))
            im, ro = self.grab(f"tile_{i}", n=1)
            det = find_dark_square(im, disk=project_disk(im.shape, ro, lens), row0=ro["_row0"])
            if "u" in det:
                x, y = px_to_stage(im.shape, ro, det["u"], det["v"])
                c = dict(x=x, y=y, side=det["side"] * ro["pixel"], source=f"tile_{i}", z=det["z"])
                if det["ok"] and self.in_range(x, y):
                    return [c] + sorted(weak, key=lambda e: -e["z"])
                if det.get("z", 0) >= .6 * OV_Z_MIN:
                    weak.append(c)
        return sorted(weak, key=lambda e: -e["z"])

    def confirm(self, cand, aggressive):
        """Zoom on a candidate, measure its centre with subpixel edges, move the stage onto it."""
        if not self.in_range(cand["x"], cand["y"]):
            raise RuntimeError("candidate beyond stage limits")
        mag = int(round(self.clamp("mag", .127 * ZOOM_FILL / cand["side"])))
        extra = {"dwell": self.dwell_zoom} if "dwell" in self.schema else {}
        self.write(stageX=cand["x"], stageY=cand["y"], mag=mag, **extra)
        # Zoom dwell defaults to 2x V6's: the same centre precision as V6's averaged pair (offline: 0.06 um
        # scatter) in one round trip. Focus stays at stage.wd: defocus shifts the image (aperture wobble).
        im, ro = self.grab("zoom_0", n=1)
        m1 = measure_zoom(im, ro, cand["side"])
        shift = np.hypot(m1["x"] - cand["x"], m1["y"] - cand["y"])
        if shift > max(6e-6, .2 * cand["side"]):
            raise RuntimeError(f"zoom centre {shift * 1e6:.1f} um from the candidate: different feature?")
        self.mark("zoom measured", ro, x_um=round(m1["x"] * 1e6, 3), y_um=round(m1["y"] * 1e6, 3),
                  sigma_um=round(m1["sigma_m"] * 1e6, 3), side_um=round(m1["side_m"] * 1e6, 2),
                  z=round(m1["det"]["z"], 1), t_proc=round(m1["det"]["t_proc"], 3))
        est, side = (m1["x"], m1["y"]), m1["side_m"]
        hfw = ro["hfw"]
        need_verify = (not aggressive) or m1["sigma_m"] > .3e-6 or shift > .15 * hfw or min(m1["fit"]["snr"]) < 6
        self.write(stageX=float(est[0]), stageY=float(est[1]))
        if not need_verify:
            ro = self.wait(SETTLE_S)
            return dict(x=est[0], y=est[1], side=side, ro=ro, checks=[m1], verified=False)
        checks = [m1]
        for cycle in range(2):
            im, ro = self.grab(f"verify_{cycle}", n=1)
            m2 = measure_zoom(im, ro, side)
            checks.append(m2)
            d = np.hypot(m2["x"] - est[0], m2["y"] - est[1])
            self.mark("verification", ro, x_um=round(m2["x"] * 1e6, 3), y_um=round(m2["y"] * 1e6, 3),
                      change_um=round(d * 1e6, 3), sigma_um=round(m2["sigma_m"] * 1e6, 3))
            if d > max(1.5e-6, 4 * np.hypot(m1["sigma_m"], m2["sigma_m"])):
                raise RuntimeError(f"zoom and verification disagree by {d * 1e6:.2f} um")
            w = np.array([1 / max(c["sigma_m"], 2e-8) ** 2 for c in checks[-2:]])
            est = tuple(float(np.average([c[k] for c in checks[-2:]], weights=w)) for k in ("x", "y"))
            off = np.hypot(est[0] - ro["stage"]["x"], est[1] - ro["stage"]["y"])
            if off <= .6e-6:
                return dict(x=est[0], y=est[1], side=side, ro=ro, checks=checks, verified=True)
            self.write(stageX=float(est[0]), stageY=float(est[1]))
        ro = self.wait(SETTLE_S)
        return dict(x=est[0], y=est[1], side=side, ro=ro, checks=checks, verified=True)

    def finish(self, result):
        args, ro = self.args, result["ro"]
        x, y = result["x"], result["y"]
        stage_off = np.hypot(ro["stage"]["x"] - x, ro["stage"]["y"] - y)
        self.result = dict(x=x, y=y, side_m=result["side"], verified=result["verified"],
                           stage_offset_um=stage_off * 1e6,
                           checks=[dict(x=c["x"], y=c["y"], sigma_m=c["sigma_m"], side_m=c["side_m"])
                                   for c in result["checks"]])
        print(f"Estimated answer X={x:.10g} m, Y={y:.10g} m | stage offset {stage_off * 1e6:.3f} um")
        problems = []
        if ro["scan"]["frozen"]:
            problems.append("scan frozen")
        if ro["detector"] != "bse":
            problems.append("detector changed")
        if ro.get("charging"):
            problems.append("charging")
        if ro.get("touchAlarm"):
            problems.append("touch alarm")
        if stage_off > 1.5e-6:
            problems.append("stage not on target")
        if result["side"] / ro["pixel"] < 15 or result["side"] > .8 * ro["hfw"] * .75:
            problems.append("target size in field outside 15 px .. field of view")
        if abs(ro["focus"] - ro["stage"]["wd"]) > 30e-6:
            problems.append("focus far from working distance")
        if problems:
            raise RuntimeError("Pre-submission checks failed: " + ", ".join(problems) + ". No answer sent.")
        if not args.submit:
            print("Review only (--submit not given). No answer sent.")
            return
        if args.scored:
            run = self.run_state or (self.s.state().get("run") or {})
            if (run.get("attempts_used") or 0) != 0:
                raise RuntimeError("Could not confirm zero previous attempts. No answer sent.")
        self.mark("submitting one answer", ro, run_state=self.run_state)
        self.log["submission_sent"] = True
        try:
            verdict = self.s.submit(x=float(x), y=float(y))
        except Exception as exc:
            self.log["submit_error"] = repr(exc)
            print("SUBMISSION OUTCOME UNKNOWN:", exc)
            print("Do NOT resubmit blindly. Run --check-account to see status and attempts first.")
            raise SystemExit(2)
        self.mark("verdict received")
        self.log["verdict"] = verdict
        print("Verdict:", verdict)
        print("SUCCESS" if verdict.get("correct") else "Not accepted. No automatic resubmission.")

    # ---- after the time-critical part
    def save(self):
        self.log["local_elapsed_s"] = round(time.perf_counter() - self.t0, 3)
        self.log["requests"] = type(self.client).requests
        try:
            self.log["final_run_state"] = self.s.state().get("run")
        except Exception:
            pass
        for name, (im, ro) in self.frames.items():
            np.save(self.folder / f"{name}.npy", im)
            (self.folder / f"{name}.json").write_text(json.dumps(ro, indent=2), encoding="utf8")
        if hasattr(self, "lens"):
            lx, ly, lr = self.lens
            (self.folder / "lens.json").write_text(json.dumps(dict(x_m=lx, y_m=ly, radius_m=lr)))
        if hasattr(self, "result"):
            (self.folder / "center.json").write_text(json.dumps(self.result, indent=2))
        if self.log.get("verdict") is not None:
            (self.folder / "verdict.json").write_text(json.dumps(self.log["verdict"], indent=2))
        (self.folder / "timing.json").write_text(json.dumps(self.log, indent=2, default=str), encoding="utf8")
        try:
            plot_frames(self.folder, self.frames)
        except Exception as exc:
            print("Plots unavailable:", exc)


def plot_frames(folder, frames):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, (im, ro) in frames.items():
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        lo, hi = np.percentile(im, [1, 99])
        ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(f"{name} | {ro['mag']:.0f}x")
        ax.axis("off")
        fig.savefig(folder / f"{name}.png", dpi=90)
        plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Offline replay
# ----------------------------------------------------------------------------------------------
def replay(source):
    """Analyse a saved run folder or ZIP. Overview-type frames -> detector; zoom-type frames -> edge fit."""
    import io
    import zipfile
    from contextlib import nullcontext
    src = Path(source)
    out = Path.cwd() / datetime.now().strftime("replay_v7_%Y%m%d_%H%M%S")
    out.mkdir()
    rows = []
    with (zipfile.ZipFile(src) if src.is_file() else nullcontext(None)) as z:
        names = sorted(z.namelist() if z else [p.relative_to(src).as_posix() for p in src.rglob("*.npy")])

        def load(rel):
            return z.read(rel) if z else (src / rel).read_bytes()
        lens = None
        meta = [n for n in names if n.endswith("lens.json")] if z else \
            ([p.relative_to(src).as_posix() for p in src.rglob("lens.json")])
        if meta:
            info = json.loads(load(meta[0]))
            lens = (info["x_m"], info["y_m"], info["radius_m"])
        side_m = None
        for rel in names:
            if not rel.endswith(".npy"):
                continue
            stem = Path(rel).stem
            im = np.load(io.BytesIO(load(rel)), allow_pickle=False)
            if im.ndim == 3:
                im = im.mean(axis=0)
            try:
                ro = json.loads(load(rel[:-4] + ".json"))
            except Exception:
                continue
            if ro["scan"]["frozen"]:
                continue
            row = dict(frame=stem, mag=ro["mag"])
            if ro["mag"] <= 400:
                disk = lens_disk(im)
                if disk is None and lens is not None:
                    disk = project_disk(im.shape, ro, lens)
                if disk is None:
                    row["result"] = "no lens"
                else:
                    d = find_dark_square(im, disk=disk, row0=ro.get("_row0", 0))
                    row.update(ok=d["ok"], z=round(d.get("z", 0), 2), ratio=round(d.get("ratio", 0), 2),
                               t_proc_s=round(d["t_proc"], 3))
                    if "u" in d:
                        x, y = px_to_stage(im.shape, ro, d["u"], d["v"])
                        row.update(x_um=round(x * 1e6, 3), y_um=round(y * 1e6, 3),
                                   side_um=round(d["side"] * ro["pixel"] * 1e6, 2))
                        if d["ok"]:
                            side_m = side_m or d["side"] * ro["pixel"]
            else:
                try:
                    m = measure_zoom(im, ro, side_m if side_m else _guess_side(im, ro))
                    row.update(ok=True, x_um=round(m["x"] * 1e6, 3), y_um=round(m["y"] * 1e6, 3),
                               side_um=round(m["side_m"] * 1e6, 2), sigma_um=round(m["sigma_m"] * 1e6, 3))
                except RuntimeError as exc:
                    row.update(ok=False, result=str(exc))
            rows.append(row)
            print(row)
    (out / "replay.json").write_text(json.dumps(rows, indent=2))
    print("Offline results:", out)
    return rows


def _guess_side(im, ro):
    d = find_dark_square(im, near=(im.shape[1] / 2, im.shape[0] / 2), near_radius=.3 * im.shape[1])
    return d.get("side", 200) * ro["pixel"]


def sandbox(client, args):
    """Rehearse the full V7 sequence in an unscored sandbox with the practice specimen. Never submits."""
    spec = client.challenge(PRACTICE_ID).get("specimen")
    for old in client.sessions():           # one sandbox per operator: close a leftover one
        if old.challenge is None:
            old.close()
    session = client.session(specimen=spec, seed=args.seed)
    args.submit = False
    folder = RUNS_DIR / datetime.now().strftime(f"pillars_v7_{args.mode}_sandbox_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    print("Sandbox specimen:", spec, "| seed:", args.seed, "| results:", folder)
    run = Run(session, client, folder, args)
    try:
        run.run()
    except RuntimeError as exc:
        print("Stopped:", exc)
    finally:
        run.save()
        try:
            session.close()
        except Exception:
            pass
        print("Frames:", run.log["frames"], "| writes:", run.log["writes"], "| requests:", run.log.get("requests"))
    return 0


# ----------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Missing pillars V7. Practice by default; nothing is submitted "
                                            "without --submit; scored runs need --scored --submit.")
    p.add_argument("--mode", choices=("conservative", "aggressive"), default="conservative")
    p.add_argument("--submit", action="store_true", help="Send ONE answer after all checks pass.")
    p.add_argument("--scored", action="store_true", help="With --submit: the real one-answer challenge.")
    p.add_argument("--check-account", action="store_true", help="Read-only account and challenge report.")
    p.add_argument("--prompt-key", action="store_true", help="Ignore SEMTWIN_KEY and ask for the key.")
    p.add_argument("--replay", type=Path, help="Analyse a saved folder or ZIP offline.")
    p.add_argument("--dwell-overview", type=float, help="Overview dwell [us] (default 6 aggressive, 9 conservative).")
    p.add_argument("--dwell-zoom", type=float, help="Zoom/verification dwell [us] (default 6).")
    p.add_argument("--inspect", type=int, default=3, choices=range(1, 6), help="Max candidates to zoom on.")
    p.add_argument("--sandbox", action="store_true", help="Unscored rehearsal on the practice specimen "
                                                          "(sandbox session, review only, never submits).")
    p.add_argument("--seed", type=int, help="Sandbox specimen seed (default: server's choice).")
    args = p.parse_args()
    if args.scored and (not args.submit or args.replay or args.check_account or args.sandbox):
        p.error("A scored run requires --scored --submit together (and no --replay / --check-account / --sandbox).")
    if args.sandbox and args.submit:
        p.error("--sandbox never submits; drop --submit.")
    if args.replay:
        replay(args.replay)
        return 0
    from semtwin import TwinError
    client = make_client(args.prompt_key)
    try:
        if args.check_account:
            check_account(client)
            return 0
        if args.sandbox:
            return sandbox(client, args)
        cid = SCORED_ID if args.scored else PRACTICE_ID
        if args.scored and not confirm_scored(client):
            return 1
        task = client.challenge(cid)
        if task["status"] not in ("available", "open"):
            print("Challenge unavailable. Status:", task["status"], "(V7 never restarts a run.)")
            return 1
        folder = RUNS_DIR / datetime.now().strftime(f"pillars_v7_{args.mode}_{'scored' if args.scored else 'practice'}_%Y%m%d_%H%M%S")
        folder.mkdir(parents=True)
        print("Challenge:", cid, "| mode:", args.mode, "| submit:", args.submit, "| results:", folder)
        session = client.start(cid)
        run = Run(session, client, folder, args)
        try:
            run.run()
        finally:
            run.save()
            print("Frames:", run.log["frames"], "| writes:", run.log["writes"], "| requests:", run.log.get("requests"),
                  "| timing:", folder / "timing.json")
    except (TwinError, RuntimeError) as exc:
        print("Stopped:", exc)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Run --check-account before doing anything else.")
        return 1
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

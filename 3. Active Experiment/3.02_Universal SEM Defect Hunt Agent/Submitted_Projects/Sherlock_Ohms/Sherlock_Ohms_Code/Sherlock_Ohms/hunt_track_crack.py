# SPDX-License-Identifier: CECILL-B
"""PRACTICE-ONLY solver for try-hunt-track-crack ("Open track"): find the centre of a COMPLETE break in one wire of
the fourth metal layer (M4) in the stepped window of the asic chip; a surface scratch does not count. Locate answer
(stage x, y) within 0.6 um; the target must be in view, >= 15 px across and sharp at the answer.

It never starts or answers the scored challenge 'hunt-track-crack' (hunt_common.SafeSession refuses it). By default
it locates and verifies only; ``--submit-practice`` sends ONE practice answer when every check passes.

Spyder:
    %run hunt_track_crack.py                      (locate only)
    %run hunt_track_crack.py --submit-practice
    %run hunt_track_crack.py --sandbox --debug-frames
Logs: hunt_runs/track_crack/ (log.txt, summary.json with every focus curve, window/final PNGs).

Navigation, focus, zoom and answer logic: asic_nav.AsicHunt. Task-specific here: layer M4 and ``detect_breaks``:
  a break = along one wire, ALL three sub-strips (left edge, centre, right edge) fall to the dielectric level over
  the same run (both edges interrupted), the ends are straight (sub-strip run lengths agree), the break level
  matches the gap level, the dielectric beside the break is unchanged (no dust / scratch spilling into the gaps),
  and the neighbouring wires show no dip nearby (a scratch crosses several wires; a partial dip = scratch).
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

if __name__ == '__main__':                               # fresh helper modules on every %run
    for _n in list(sys.modules):
        if _n.split('.')[0] in ('hunt_common', 'asic_nav', 'hunt_particle_find', 'proposals', 'fine_focus'):
            sys.modules.pop(_n, None)

import numpy as np  # noqa: E402

import asic_nav as AN  # noqa: E402

try:                                                    # optional fast high-mag focus + stig (one call)
    import fine_focus as FF  # noqa: E402
except ImportError:
    FF = None

PRACTICE_ID = 'try-hunt-track-crack'
TASK_DIR = 'track_crack'


def final_focus(scope, sess, uv, size_px, log, fallback=None):
    """The WHOLE final high-mag focus / stig step. Uses fine_focus.fine_focus when that module exists and reports
    status 'ok'; otherwise ``fallback()`` (asic_nav: symmetric hunt_common focus bracket, 7 points x 2 frames, wire
    profile + defect-ROI metric, ~7-11 actions). Returns a dict with 'status', 'method' and the logged curve."""
    if FF is not None:
        try:
            r = FF.fine_focus(scope, sess, roi_uv=uv, roi_size_px=size_px, log=log)
            if isinstance(r, dict) and r.get('status') == 'ok':
                r['method'] = 'fine_focus'
                log(f"  final focus: fine_focus ok ({ {k: r[k] for k in r if k in ('focus', 'stigX', 'stigY', 'actions')} })")
                return r
            log(f"  final focus: fine_focus status {r.get('status') if isinstance(r, dict) else r!r}: fallback")
        except Exception as e:                           # noqa: BLE001
            log(f'  final focus: fine_focus failed ({type(e).__name__}: {e}): fallback')
    r = dict(fallback() if fallback else {'status': 'none'})
    r['method'] = 'hunt_common bracket'
    return r


def detect_breaks(wf, lay, pixel, min_len_m=0.15e-6, max_len_m=None, z_break=0.45, z_mean=0.35, gap_tol=0.3,
                  neigh_z=0.65, edge_tol=0.3, level_tol=0.15):
    """Complete breaks in the wires of a WireFrame. Returns candidate dicts (wire-frame a, c) with checks."""
    W = wf.W
    na = wf.na
    con = lay['contrast']
    if con <= 0 or lay['snr'] < 0.3:
        return []
    m_lvl, g_lvl = lay['m_lvl'], lay['g_lvl']
    pitch = lay['pitch'] or 2 * lay['width']
    width = lay['width']
    min_len = max(2, int(round(min_len_m / pixel)))
    max_len = int(round((max_len_m or max(4 * width * pixel, 3e-6)) / pixel))

    def z(p):
        return (p - g_lvl) / con

    wires = lay['wires']
    # along z profiles per wire (3 sub-strips + whole), smoothed for the noise
    prof = []
    for wi in wires:
        sw = max(1, (wi['e'] - wi['s']) // 3)
        r = AN.smooth_radius(lay['noise_px'], con, sw, pixel)
        strips = [AN.box1(z(AN.strip_profile(wf, s, e)), r, 0) for s, e in AN.thirds(wi['s'], wi['e'])]
        whole = AN.box1(z(AN.strip_profile(wf, wi['s'], wi['e'])), r, 0)
        raw = z(AN.strip_profile(wf, wi['s'], wi['e']))
        prof.append(dict(strips=strips, whole=whole, r=r, raw=raw, w=max(1, wi['e'] - wi['s'])))
    gprof = []
    for g in lay['gaps']:
        if g['w'] >= 1:
            k = 1 if g['w'] > 3 else 0
            gprof.append(AN.box1(z(AN.strip_profile(wf, g['s'] + k, g['e'] - k)), prof[0]['r'], 0))
        else:
            gprof.append(None)
    out = []
    for i, wi in enumerate(wires):
        if wi['partial']:
            continue
        P = prof[i]
        low = np.all(np.array(P['strips']) < z_break, axis=0)
        for a0, a1 in AN.runs(low):
            L = a1 - a0
            if L < min_len or L > max_len:
                continue
            checks, why = {}, []
            seg = slice(a0, a1)
            mean_z = float(np.mean(P['whole'][seg]))
            strip_means = [float(np.mean(s[seg])) for s in P['strips']]
            noise_m = lay['noise_px'] / con / math.sqrt(max(1, wi['w']) * L)
            # a break only a few px long is partly filled by the beam blur: relax the level tests at low mag (the
            # zoom ladder re-detects at high mag where L >> blur and the strict values apply)
            blur_allow = 0.4 * max(0.0, 1.0 - L / 10.0)
            checks['complete_across'] = max(strip_means) < z_break + 0.5 * blur_allow
            # the break shows the dielectric itself (dust is darker in BSE / brighter in SE than the dielectric)
            checks['reaches_dielectric'] = mean_z < z_mean + blur_allow and \
                abs(mean_z) < level_tol + blur_allow + 3 * noise_m
            # straight ends: per-strip run lengths agree
            lens = []
            for s in P['strips']:
                m = s < 0.5
                lo = a0
                while lo > 0 and m[lo - 1]:
                    lo -= 1
                hi = a1
                while hi < na and m[hi]:
                    hi += 1
                lens.append(hi - lo)
            # the along smoothing (radius r) and the strip noise blur each end by ~r: allow that much disagreement
            checks['straight_ends'] = (max(lens) - min(lens)) <= max(2, edge_tol * np.median(lens), 2 * P['r'] + 1)
            # dielectric beside the break unchanged
            w0, w1 = max(0, a0 - L), min(na, a1 + L)
            side = []
            for gi, g in enumerate(lay['gaps']):
                if (g['left'] == i or g['right'] == i) and gprof[gi] is not None:
                    gw = max(1, g['w'] - 2)
                    nz = lay['noise_px'] / con / math.sqrt(gw * max(1, w1 - w0))
                    side.append(float(np.max(np.abs(gprof[gi][w0:w1]))) < gap_tol + 0.25 and
                                abs(float(np.mean(gprof[gi][a0:a1]))) < level_tol + 3 * nz * math.sqrt(
                                    max(1, w1 - w0) / max(1, L)))
            checks['gaps_beside_clean'] = bool(side) and all(side)
            # neighbouring wires: no dip near the break (scratch / big dust cross several wires)
            reach = int(round(2.5 * pitch + L))
            n0, n1 = max(0, a0 - reach), min(na, a1 + reach)
            # a scratch dips the neighbour over a run comparable to L: smooth the neighbour over ~L before taking the
            # minimum, and allow the noise of that smoothed profile (min of ~(n1-n0)/rn samples ~ -3 sigma) so pixel
            # noise on a low-SNR frame does not veto a real break; never below 0.45 (a half-depth dip still vetoes)
            nmin, nthr = [], []
            for j in (i - 1, i + 1):
                if 0 <= j < len(wires):
                    rn = max(prof[j]['r'], L // 2)
                    pn = AN.box1(prof[j]['raw'], rn, 0)
                    nz = lay['noise_px'] / con / math.sqrt(prof[j]['w'] * (2 * rn + 1))
                    nmin.append(float(np.min(pn[n0:n1])))
                    nthr.append(max(0.45, neigh_z - 3.0 * nz))
            checks['neighbours_intact'] = all(v > t for v, t in zip(nmin, nthr))
            checks['not_at_frame_edge'] = a0 > 1 and a1 < na - 1
            ok = all(checks.values())
            why = [k for k, v in checks.items() if not v]
            depth = 1.0 - mean_z
            noise_z = lay['noise_px'] / con / math.sqrt(max(1, wi['w']) * max(1, L))
            score = depth / (noise_z + 1e-6) * (1.0 if ok else 0.3)
            out.append(dict(a=(a0 + a1 - 1) / 2.0, c=wi['c'], wire=i, len_px=float(L), width_px=float(wi['w']),
                            size_px=float(min(L, wi['w'])), extent_px=float(max(L, wi['w'])), depth=depth,
                            strip_means=strip_means, strip_lens=lens, neighbour_min_z=nmin,
                            score=float(score), ok=bool(ok), checks=checks, why=','.join(why),
                            len_m=L * pixel, width_m=wi['w'] * pixel))
    return out


class TrackCrack(AN.AsicHunt):
    layer = 'M4'
    final_px = 30.0                  # the break length (smallest dimension) spans ~30 px at the final mag
    # live 17:54: dose-capped 0.41 us / 0.35 s scan frames at 53 nm gave snr 1.1-1.3 and every break candidate failed
    # on noise. Scan on SLOW frames (3 s, ~3.5 us at 1024x768; one back-off to 1.5 s if charging trips) at a coarser
    # ~95 nm pixel (wire 0.63 um ~ 6.5 px, pitch ~17 px): ~2.6x the SNR per pixel, ~40 % fewer tiles.
    scan_frame_s = 3.0
    tune_frame_s = 1.2
    scan_px_per_width = 6.5

    def scan_pixel(self, band):
        w = band.get('width_m') or 1e-6
        p = band.get('pitch_m') or 2.5 * w
        pix = min(w / self.scan_px_per_width, p / 14.0)
        return float(min(max(pix, 0.05e-6), 0.25e-6))

    def detector(self, wf, lay, pixel):
        return detect_breaks(wf, lay, pixel)

    def final_pixel(self, cand):
        """Final pixel: the break length (the server's target size, >= 15 px) spans ~22 px; the wire width >= 15 px;
        never more zoom than width / 60 nor than final_pixel_min (~6000x): higher mags only charge and make 'sharp'
        harder. (A 14 px break was refused live in the fakes as 'target too small'.)"""
        pix = cand['pixel']
        p = max(cand['width_px'] * pix / 60.0, min(cand['len_px'] * pix / 22.0, cand['width_px'] * pix / 15.0))
        return float(min(max(p, self.final_pixel_min), self.final_pixel_max))

    def final_focus(self, band):
        d = self.state.get('last_det') or {}
        uv = (d['u'], d['v']) if d else None
        size = float(d.get('extent_px') or d.get('size_px') or 30.0)
        r = final_focus(self.sc, self.sess, uv, size, self.log, fallback=lambda: AN.AsicHunt.final_focus(self, band))
        self.S['final_focus'] = r
        return r

    def final_checks(self, img, ro, det, last, lock, fb):
        c = super().final_checks(img, ro, det, last, lock, fb)
        # target size: the broken wire's width (>= 15 px); the gap itself only has to be clearly resolved
        c.pop('size>=15px', None)
        c['wire_width>=15px'] = float(last.get('width_px') or 0) >= 15.0
        c['gap>=6px'] = float(last.get('len_px') or 0) >= 6.0
        ch = last.get('checks') or {}
        c['break_complete_across_wire'] = bool(ch.get('complete_across'))
        c['not_a_scratch'] = bool(ch.get('neighbours_intact')) and bool(ch.get('gaps_beside_clean'))
        return c


def main(argv=None, client=None, root=None, echo=print):
    return AN.run_main(PRACTICE_ID, TASK_DIR, TrackCrack, argv=argv, client=client, root=root, echo=echo,
                       description='PRACTICE-ONLY open-track (M4 break) finder for ' + PRACTICE_ID)


def solve(client, submit=False, root=None, argv=(), echo=None):
    """Offline / programmatic entry: run on ``client`` (e.g. tests/fake_specimen.make_client('track-crack')),
    logs under ``root``/track_crack (default hunt_runs/). Returns the result dict (or None)."""
    args = list(argv) + (['--submit-practice'] if submit else [])
    return main(args, client=client, root=root, echo=echo)


def _in_ipython():
    try:
        return __IPYTHON__                               # noqa: F821
    except NameError:
        return False


if __name__ == '__main__':
    res = main()
    if not _in_ipython():
        sys.exit(0 if res and res.get('ok') else 1)

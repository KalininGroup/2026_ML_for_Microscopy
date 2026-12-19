"""Build try1/skill.py from try0/skill.py by exact replacements (asserted)."""
import sys
BASE = "results/factory_runs/1218-030747_find_particles_X9/loop5/find_particles/try0/skill.py"
OUT = "results/factory_runs/1218-030747_find_particles_X9/loop5/find_particles/try1/skill.py"
s = open(BASE).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) >= 1, old[:80]
    s = s.replace(old, new, count)


# ---- 1. helper: half-depth profile sizing of a resolved rod
rep('''EDGE_MIN_PIXELS = 10.0 ''', '''RESOLVED_ROD_PIXELS = 6.0     # a rod is "resolved" when the narrowest wanted rod is at least this many pixels wide


def _rod_min_width_nm(lo, asp0):
    """Width (nm) of the thinnest wanted rod: d_eq = (1.5 w^2 L)^(1/3) with L = aspect * w  ->  w = d_eq / (1.5 aspect)^(1/3)."""
    return lo / (1.5 * max(asp0, 1.0)) ** (1.0 / 3.0)


def _half_cross(prof, step, centre_idx, depth):
    """Distance (same unit as step) between the two half-depth crossings of a 1-D dark profile, walking outwards from
    centre_idx; None if either side does not come back above half the depth inside the profile."""
    half = 0.5 * depth                                             # depth < 0: the profile is dark (negative)
    res = []
    for sgn in (1, -1):
        i = centre_idx
        found = None
        while 0 <= i + sgn < len(prof):
            a, b = prof[i], prof[i + sgn]
            if a < half <= b:
                t = 0.0 if b == a else (half - a) / (b - a)
                found = (abs(i - centre_idx) + t) * step
                break
            i += sgn
        if found is None:
            return None
        res.append(found)
    return res[0] + res[1]


def _rod_profile(r1, px, cx, cy, theta, major_px, minor_px):
    """Half-depth width and length (nm) of a resolved rod from its own profiles on the lightly smoothed image r1.
    The image is sampled on a grid rotated into the rod axes (u along, v across; theta = skimage orientation: the axis
    direction in (row, col) is (cos theta, sin theta)).  Width: mean of the cross profile over the middle third of the
    length.  Length: mean of the axial profile over the middle of the width (the projected thickness of a cylinder is
    constant along its axis, so the length is its half-depth extent).  Returns (full width at half depth, length at
    half depth) or None."""
    st = 0.5
    ul = 0.5 * major_px + 6.0
    vl = 0.5 * minor_px + 6.0
    us = np.arange(-ul, ul + 1e-9, st)
    vs = np.arange(-vl, vl + 1e-9, st)
    U, V = np.meshgrid(us, vs, indexing="ij")
    rr = cy + U * math.cos(theta) - V * math.sin(theta)
    cc = cx + U * math.sin(theta) + V * math.cos(theta)
    g = ndi.map_coordinates(r1, [rr, cc], order=1, mode="nearest")
    ic_u, ic_v = len(us) // 2, len(vs) // 2
    mid_u = np.abs(us) <= max(1.0, 0.3 * 0.5 * major_px)
    cross = g[mid_u, :].mean(axis=0)                                # profile across the rod
    core_v = np.abs(vs) <= 1.0
    depth_w = float(cross[core_v].mean())
    if depth_w >= 0:
        return None
    fw = _half_cross(cross, st, ic_v, depth_w)
    mid_v = np.abs(vs) <= max(1.0, 0.3 * 0.5 * minor_px)
    axial = g[:, mid_v].mean(axis=1)
    core_u = np.abs(us) <= max(1.5, 0.25 * 0.5 * major_px)
    depth_l = float(axial[core_u].mean())
    if depth_l >= 0:
        return None
    fl = _half_cross(axial, st, ic_u, depth_l)
    if fw is None or fl is None:
        return None
    return fw * px, fl * px


EDGE_MIN_PIXELS = 10.0 ''')

# ---- 2. _detect: new args and the resolved-rod branch
rep('def _detect(d, px, lo, hi, asp, stats, flat=None):', 'def _detect(d, px, lo, hi, asp, stats, flat=None, resolved=False, fringe_nm=0.0):')
rep('''            if needles:
                if el < 0.8 * asp[0]:
                    continue
                w_mean = A / max(Lm, 1e-6)
                deq = (1.5 * w_mean * w_mean * Lm) ** (1.0 / 3.0)
                ae = Lm / max(w_mean, 1e-6)
''', '''            fw = fl = dh = None
            if needles:
                if el < 0.8 * asp[0]:
                    continue
                w_mean = A / max(Lm, 1e-6)
                deq = (1.5 * w_mean * w_mean * Lm) ** (1.0 / 3.0)
                ae = Lm / max(w_mean, 1e-6)
                if resolved:
                    # resolved rods: size from the rod's own half-depth profiles (blur independent), no class margin
                    pr = _rod_profile(r1, px, cx, cy, float(p.orientation), p.axis_major_length, p.axis_minor_length)
                    if pr is None:
                        stats["rod_profile_failed"] = stats.get("rod_profile_failed", 0) + 1
                        continue
                    fw, fl = pr
                    # the dark core of a defocused rod is narrower than its body by about one Fresnel fringe width
                    wd = fw / ROD_WIDTH_FACTOR + fringe_nm
                    dh = (1.5 * wd * wd * fl) ** (1.0 / 3.0)
                    deq = dh
                    ae = fl / max(wd, 1e-6)
                    if ae < 0.8 * asp[0]:
                        continue                                 # the refined profiles are not elongated enough
                    stats["rod_profile_ok"] = stats.get("rod_profile_ok", 0) + 1
''')
rep('''                lo_eff = 0.7 * lo
            else:''', '''                lo_eff = lo if resolved else 0.7 * lo
            else:''')
rep('''EDGE_MIN_PIXELS = 10.0 ''', '''ROD_WIDTH_FACTOR = 0.866      # a cylinder's projected thickness 2 sqrt(R^2 - x^2) is half its maximum at |x| = 0.866 R
EDGE_MIN_PIXELS = 10.0 ''')

# ---- 3. run(): decide resolved
rep('''        for t in tiles:
            stats = {}
            fl = _flat(t["img"], t["px"])
            tile_dark.append(_detect(t["img"], t["px"], lo, hi, asp, stats, flat=fl))''', '''        resolved = (asp[0] >= 2.0) and (_rod_min_width_nm(lo, asp[0]) / t0_["px"] >= RESOLVED_ROD_PIXELS)
        log["rod_sizing"] = "half-depth profiles" if resolved else ("area at 3 sigma, lower limit 0.7 x lo" if asp[0] >= 2.0 else "not rods")
        fringe_nm = math.sqrt(_wavelength_nm(kv) * uf_nm)        # Fresnel fringe width at the working defocus (nm)
        log["fringe_width_nm"] = round(fringe_nm, 2)
        prof_ok = prof_fail = 0
        for t in tiles:
            stats = {}
            fl = _flat(t["img"], t["px"])
            tile_dark.append(_detect(t["img"], t["px"], lo, hi, asp, stats, flat=fl, resolved=resolved, fringe_nm=fringe_nm))
            prof_ok += stats.get("rod_profile_ok", 0)
            prof_fail += stats.get("rod_profile_failed", 0)''')
rep('''        log["detections_per_tile"] = per_tile''', '''        log["rod_profiles"] = {"ok": prof_ok, "failed": prof_fail}
        log["detections_per_tile"] = per_tile''')
open(OUT, "w").write(s)
print("written", OUT, len(s))

"""SI S4. Register the TS014 survey to TS016 with central and broad depth windows."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")
import numpy as np
from scipy import fft
from scipy import ndimage as ndi
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare import MAN, extract, verify

import float_search as search
from float_search import band, raw, window_std, write_json

LO = json.loads((HERE / "input_016.json").read_text(encoding="utf8"))["016"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


S = MAN["014"]["voxel_nm"] / LO["voxel_nm"]
assert S == 4 / 14
CENTER = (np.array(MAN["014"]["shape_zyx"]) - 1) / 2
INPUTS = {"014": MAN["014"]["sha256"], "016": LO["sha256"]}


def low():
    p = search.RAW / LO["filename"]
    assert p.stat().st_size == LO["bytes"] and LO["offset"] == 1024 and LO["dtype"] == "<f4"
    return np.memmap(p, dtype="<f4", shape=tuple(LO["shape_zyx"]), mode="r", offset=1024)


def rotation(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def matrix(point, angle):
    T = np.eye(4)
    T[:3, :3] = rotation(angle) * S
    T[:3, 3] = np.array(point) - T[:3, :3] @ CENTER
    np.testing.assert_allclose(T @ np.r_[CENTER, 1], np.r_[point, 1], atol=1e-10)
    return T


def clip(a, lo=48, hi=150):
    v = np.add(a, np.float32(2.0))
    v *= 64
    np.clip(v, lo, hi, out=v)
    return v


def template(step, shape, box):
    # Centered box averaging at 7 or 3.5 medium voxels per search sample.
    # Slabs avoid materializing three copies of the full volume.
    starts = CENTER - (np.array(shape) - 1) * step / (2 * S)
    d = step / S
    m = raw("014")
    out = np.empty(shape, "f")
    for k in range(0, shape[0], 6):
        cut = out[k : k + 6]
        begin = starts[0] + k * d
        z = max(0, int(begin) - box)
        zz = min(len(m), math.ceil(begin + (len(cut) - 1) * d) + box + 1)
        data = ndi.uniform_filter(clip(m[z:zz]), size=box)
        ndi.affine_transform(
            data, np.eye(3) * d, offset=[begin - z, *starts[1:]], output=cut, order=1
        )
    return out


def coarse():
    # A 28 nm grid over every complete 21x159x159 template, including both endpoints in Z.
    shape = (21, 159, 159)
    t = band(template(2, shape, 7), 0.38, 0.52, 3.5)
    t = (t - t.mean()) / t.std()
    l = low()
    b = np.empty((491, 502, 502), "f")
    for i in range(0, 491, 16):
        x = clip(l[2 * i : 2 * i + 32], 50, 140)
        b[i : i + 16] = x.reshape(-1, 2, 502, 2, 502, 2).mean((1, 3, 5), dtype="f")
    scores = np.empty(tuple(np.subtract(b.shape, t.shape) + 1), "f")
    block = 60
    size = (block + 20, 504, 504)
    tf = fft.rfftn(t, size, workers=6).conj()
    for k in range(0, len(scores), block):
        # Halo for the Z Gaussian kernel, and separate valid correlation on each block.
        v = max(0, k - 3)
        data = band(b[v : k + block + 23], 0.38, 0.52, 3.5)[k - v : k - v + block + 20]
        sd = window_std(data, shape)[10:-10, 79:-79, 79:-79]
        r = fft.rfftn(data, size, workers=6)
        r *= tf
        c = fft.irfftn(r, size, workers=6, overwrite_x=True)
        scores[k : k + block] = c[: sd.shape[0], : sd.shape[1], : sd.shape[2]] / sd / t.size
        del r, c, sd, data
    assert np.isfinite(scores).all()
    mx = np.unravel_index(scores.argmax(), scores.shape)
    point = 2 * np.array(mx) + np.array(shape) - 0.5
    result = {
        "center_zyx": point.tolist(),
        "zncc": float(scores[mx]),
        "window_zyx": shape,
        "voxel_nm": 28,
    }
    # Compare against other XY placements >= 50 low voxels away, at any depth.
    yy, xx = np.ogrid[: scores.shape[1], : scores.shape[2]]
    away = (yy - mx[1]) ** 2 + (xx - mx[2]) ** 2 >= 25**2
    xy = scores.max(0)
    alt = np.unravel_index(np.where(away, xy, -np.inf).argmax(), xy.shape)
    q = np.array([scores[:, *alt].argmax(), *alt])
    result.update(
        distant_zncc=float(xy[alt]),
        distant_center_zyx=(2 * q + np.array(shape) - 0.5).tolist(),
        min_distance_xy_low_voxels=50,
    )
    print("coarse", result, flush=True)
    return result


def fine(init):
    h = band(template(1, (41, 311, 311), 5), 0.6, 0.75, 5)
    p = np.rint(init["center_zyx"]).astype(int)
    half = np.array([48, 171, 171])
    crop = tuple(slice(a - b, a + b + 1) for a, b in zip(p, half))
    l = band(clip(low()[crop]), 0.6, 0.75, 5)
    assert tuple(l.shape) == tuple(2 * half + 1)
    a = h[12:29]
    std = window_std(l, a.shape)[8:-8, 155:-155, 155:-155]
    size = (98, 343, 343)
    w = fft.rfftn(l, size, workers=6)
    af = (a - a.mean()) / a.std()
    cc = fft.irfftn(w * fft.rfftn(af, size, workers=6).conj(), size, workers=6)
    cc = cc[:81, :33, :33] / std / a.size
    z0, _, _ = np.unravel_index(cc.argmax(), cc.shape)
    # Use all 17 slices and search the same half-degree angles around zero.
    sub = l[z0 : z0 + 17]
    lf = fft.rfftn(sub, axes=(1, 2), workers=6)
    trials = []
    for ang in np.arange(-3, 3.01, 0.5):
        th = ndi.rotate(a, -ang, axes=(1, 2), order=1, mode="reflect", reshape=False)
        th = (th - th.mean()) / th.std()
        f = fft.rfftn(th, sub.shape[1:], axes=(1, 2), workers=6)
        corr = fft.irfftn((lf * f.conj()).sum(0), sub.shape[1:], workers=6)
        corr = corr[:33, :33] / std[z0] / th.size
        yy, xx = np.unravel_index(corr.argmax(), corr.shape)
        point = p + np.array([z0 - 40, yy - 16, xx - 16])
        sc = float(corr[yy, xx])
        direct = np.corrcoef(sub[:, yy : yy + 311, xx : xx + 311].ravel(), th.ravel())[0, 1]
        assert abs(sc - direct) < 2e-5
        trials.append({"center_zyx": point.tolist(), "angle_cw_deg": float(ang), "zncc": sc})
    best = max(trials, key=lambda r: r["zncc"]).copy()
    best.update(
        window_zyx=a.shape,
        voxel_nm=14,
        T_zyx=matrix(best["center_zyx"], best["angle_cw_deg"]).tolist(),
    )
    print("refined", best, flush=True)
    return best, trials, l, h, p


def initial_search(output):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    print("hashes verified", flush=True)
    init = coarse()
    write_json(output / "coarse.json", init)
    best, trials, lo, mid, p = fine(init)
    write_json(
        output / "match.json",
        {
            "series": "G04_L15",
            "method": "IsoNet corrected_iter30 float32 3D bandpass ZNCC",
            "axis": "T_zyx @ [z014,y014,x014,1] = [z016,y016,x016,1]; zero-based voxel centers; +X right +Y down",
            "ratio": S,
            "source_center_zyx": CENTER.tolist(),
            "input_sha256": INPUTS,
            "coarse": init,
            "local": best,
            "angle_search": trials,
            "search_seconds": time.perf_counter() - start,
        },
    )
    print("elapsed", time.perf_counter() - start)
    return lo, mid, p


def transform(pose):
    _z, _y, _x, angle, percent = pose
    t = np.eye(4)
    t[:3, :3] = rotation(angle) * (S * (1 + percent / 100))
    t[:3, 3] = pose[:3] - t[:3, :3] @ CENTER
    return t


def central_fit(output, lo, mid, p):
    path = output / "match.json"
    first = json.loads(path.read_text(encoding="utf8"))["local"]
    origin = p - (np.array(lo.shape) - 1) / 2
    initial = np.r_[first["center_zyx"], first["angle_cw_deg"], 0.0]

    def grid(z0, z1, step=3):
        i = np.mgrid[z0:z1, 6:305:step, 6:305:step].reshape(3, -1)
        h = mid[tuple(i)].astype("d")
        h = (h - h.mean()) / np.linalg.norm(h - h.mean())
        return i - np.array([[20], [155], [155]]), h

    def zncc(pose, data):
        ijk, h = data
        a = pose[:3] - origin
        c = (rotation(pose[3]) * (1 + pose[4] * 0.01)) @ ijk + a[:, None]
        assert np.all(c.min(1) >= 0) and np.all(c.max(1) <= np.array(lo.shape) - 1)
        v = ndi.map_coordinates(lo, c, order=1, output="f8")
        v -= v.mean()
        return float((v @ h) / np.linalg.norm(v))

    def fit(start, g, bounds):
        def obj(d):
            return -zncc(d, g)

        res = minimize(
            obj,
            start,
            bounds=bounds,
            method="L-BFGS-B",
            options={"ftol": 1e-10, "gtol": 1e-5, "maxiter": 35, "eps": 0.0003},
        )
        print("fit", res.x, -res.fun, res.message, flush=True)
        return res.x

    b = [
        (initial[0] - 16, initial[0] + 16),
        (initial[1] - 6, initial[1] + 6),
        (initial[2] - 6, initial[2] + 6),
        (-4, 0),
        (-3, 3),
    ]
    g = grid(12, 29, 5)
    trial = fit(initial.copy(), g, b)
    # Verify Z over the full neighborhood after estimating angle and magnification.
    zs = np.arange(initial[0] - 16, initial[0] + 17)
    curve = [zncc(np.r_[z, trial[1:]], g) for z in zs]
    print(list(zip(zs.tolist(), np.round(curve, 3).tolist())), flush=True)
    trial[0] = zs[np.argmax(curve)]
    final = fit(trial, grid(12, 29, 3), b)

    def describe(pose):
        trans = transform(pose)
        return {
            "center_zyx": pose[:3].tolist(),
            "angle_cw_deg": float(pose[3]),
            "ratio": float(S * (1 + pose[4] * 0.01)),
            "relative_change_percent": float(pose[4]),
            "T_zyx": trans.tolist(),
            "T_inverse_zyx": np.linalg.inv(trans).tolist(),
        }

    checks = {}
    for k, (a, e) in enumerate([(1, 10), (12, 29), (31, 40)]):
        g = grid(a, e, 1)
        # Four decimated quadrants and the dense, central XY crop.
        q, _h = g
        qi = [(q[1] * u > 0) & (q[2] * v > 0) for u in (-1, 1) for v in (-1, 1)]

        def sub(g, ix):
            vals = g[1][ix]
            vals -= vals.mean()
            return g[0][:, ix], vals / np.linalg.norm(vals)

        checks["central" if k == 1 else ("early" if k == 0 else "late")] = {
            "medium_approx_z_centers": [float(CENTER[0] + (i - 20) / S) for i in (a, e - 1)],
            "baseline": zncc(initial, g),
            "refined": zncc(final, g),
            "baseline_quadrants": [zncc(initial, sub(g, ix)) for ix in qi],
            "refined_quadrants": [zncc(final, sub(g, ix)) for ix in qi],
        }
    print("check", checks, flush=True)
    # Separate estimates on distant slabs expose any inconsistent depth or drift.
    slabs = {}
    for label, (a, e) in zip(["early", "late"], [(1, 10), (31, 40)]):
        d = grid(a, e, 4)
        bsub = [(v - 6, v + 6) for v in final[:3]] + b[3:]
        q = fit(final.copy(), d, bsub)
        slabs[label] = dict(**describe(q), zncc=zncc(q, d))
    write_json(
        output / "refined.json",
        {
            "input_sha256": INPUTS,
            "match_sha256": sha(path),
            "method": "3D ZNCC, subvoxel translation, in-plane angle and common XYZ scale (+/-3%), no official score in objective",
            "baseline": describe(initial),
            "chosen": describe(final),
            "crop_zncc": checks,
            "outer_slab_fits": slabs,
            "z_profile": {"centers": zs.tolist(), "zncc": curve},
        },
    )


def broad_fit(output, m, p):
    src = json.loads((output / "refined.json").read_text())
    ref = src["chosen"]
    c = np.r_[ref["center_zyx"], ref["angle_cw_deg"], ref["relative_change_percent"]]
    p = p.copy()
    p[0] = 511
    half = np.array([60, 171, 171])
    origin = p - half
    l = band(clip(low()[tuple(slice(i, j + 1) for i, j in zip(origin, p + half))]), 0.6, 0.75, 5)

    # Candidate-free Z scan at the fitted XY pose. Use the central 299 x 299 grid.
    def fit(z0, z1, step):
        h = m[z0:z1, 6:305:step, 6:305:step].astype("f8")
        idx = np.mgrid[-149:150:step, -149:150:step].reshape(2, -1)

        def xy(v):
            return rotation(v[3])[1:, 1:] @ idx * (1 + v[4] * 0.01) + (v[1:3] - origin[1:])[:, None]

        q = xy(c)
        slices = np.stack([ndi.map_coordinates(a, q, order=1) for a in l])

        def norm(a):
            a = a.reshape(len(a), -1)
            a = a - a.mean(1, keepdims=True)
            return a / np.linalg.norm(a, axis=1, keepdims=True)

        corr = norm(h) @ norm(slices).T
        centers = np.arange(480, 542)
        curve = np.array(
            [
                corr[:, k - origin[0] + z0 - 20 : k - origin[0] + z1 - 20].diagonal().mean()
                for k in centers
            ]
        )
        candidates = sorted(
            [j for j in range(1, len(curve) - 1) if curve[j] >= max(curve[j - 1], curve[j + 1])],
            key=lambda j: -curve[j],
        )
        print(
            z0,
            z1,
            "depth peaks",
            [(int(centers[j]), round(float(curve[j]), 4)) for j in candidates[:5]],
            flush=True,
        )
        ind = np.mgrid[z0:z1, 6:305:step, 6:305:step].reshape(3, -1) - np.array(
            [[20], [155], [155]]
        )
        hv = h.ravel() - h.mean()
        hv /= np.linalg.norm(hv)

        def score(v):
            g = rotation(v[3]) @ ind * (1 + v[4] * 0.01) + (v[:3] - origin)[:, None]
            assert (g.min(1) >= 0).all() and (g.max(1) <= 2 * half).all()
            a = ndi.map_coordinates(l, g, order=1, output="f8")
            a -= a.mean()
            return (hv @ a) / np.linalg.norm(a)

        def optimize(p):
            b = [
                (p[0] - 6, p[0] + 6),
                (p[1] - 5, p[1] + 5),
                (p[2] - 5, p[2] + 5),
                (-4.0, 0.0),
                (-3, 3),
            ]
            r = minimize(
                lambda x: -score(x),
                p,
                method="L-BFGS-B",
                bounds=b,
                options={"maxiter": 40, "gtol": 2e-5, "eps": 2e-4, "ftol": 1e-9, "maxls": 48},
            )
            print("pose", r.x, -r.fun, "vs central pose", score(c), r.message, flush=True)
            return r

        q0 = c.copy()
        q0[0] = centers[candidates[0]]
        r = optimize(q0)
        return {
            "search_centers": centers.tolist(),
            "mean_slice_zncc": curve.tolist(),
            "central_pose_volume_zncc": float(score(c)),
            "best_params": r.x.tolist(),
            "best_volume_zncc": float(-r.fun),
            "converged": bool(r.success),
        }

    checks = {
        label: fit(a, b, step)
        for label, a, b, step in [
            ("early", 1, 10, 4),
            ("middle", 12, 29, 4),
            ("late", 31, 40, 4),
            ("full", 1, 40, 4),
        ]
    }
    v = np.array(checks["full"]["best_params"])
    T = transform(v)
    pose = {
        "center_zyx": v[:3].tolist(),
        "angle_cw_deg": float(v[3]),
        "ratio": float(S * (1 + v[4] * 0.01)),
        "relative_change_percent": float(v[4]),
        "T_zyx": T.tolist(),
        "T_inverse_zyx": np.linalg.inv(T).tolist(),
    }
    write_json(
        output / "depth.json",
        {
            "input_sha256": INPUTS,
            "chosen": pose,
            "checks": checks,
            "ref_sha256": sha(output / "refined.json"),
        },
    )


def export(output):
    poses = {}
    for label, name in (("central_17", "refined.json"), ("broad_39", "depth.json")):
        pose = json.loads((output / name).read_text(encoding="utf8"))["chosen"]
        T = np.asarray(pose["T_zyx"])
        np.testing.assert_allclose(T @ np.r_[CENTER, 1], np.r_[pose["center_zyx"], 1], atol=1e-10)
        np.testing.assert_allclose(T @ np.asarray(pose["T_inverse_zyx"]), np.eye(4), atol=1e-10)
        poses[label] = pose
    write_json(
        output / "transforms.json",
        {"source": "TS014", "reference": "TS016", "input_sha256": INPUTS, "variants": poses},
    )
    return poses


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True, help="Folder for TS014.mrc and TS016.mrc")
    cli.add_argument(
        "--output", type=Path, required=True, help="Directory for fit logs and both matrices"
    )
    cli.add_argument(
        "--archives",
        type=Path,
        help="Optionally extract missing files from the original medium and low archives",
    )
    cli.add_argument("--verify-only", action="store_true", help="Check input hashes and exit")
    args = cli.parse_args()
    search.RAW = args.data
    args.data.mkdir(exist_ok=True, parents=True)
    for rec in (MAN["014"], LO):
        path = args.data / rec["filename"]
        if not path.exists() and args.archives:
            extract(args.archives / rec["archive"], {rec["member"]: rec}, args.data)
        verify(path, rec)
    if args.verify_only:
        print("Both inputs verified.")
        return
    lo, mid, p = initial_search(args.output)
    central_fit(args.output, lo, mid, p)
    broad_fit(args.output, mid, p)
    for name, pose in export(args.output).items():
        print(name, pose["center_zyx"], pose["angle_cw_deg"], pose["ratio"])


if __name__ == "__main__":
    main()

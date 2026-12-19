"""Puts every image of a field on one grid of 1000 x 1000 pixels, the grid of its SE/BSD image, and splits fast from slow data.

    python fields.py            writes fast_<field>.npz, slow_<field>.npz and fields.json into outputs/1.22/fields/

Where each AFM and EDS image lies inside the SEM image is read from positions.json. These positions were found once, with the slow data in view:
first a linear map (physics/register.py), then a smooth correction of at most a few pixels from the same objects seen in both images. So the replay
is the case of a perfect stage. The stored numbers are the coefficients of these maps; the matching of the second step is not repeated here.
"""

import glob, json, os, pathlib, sys
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import map_coordinates

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "physics"))
from fsdata import BR, OUT, PO, ROOT, WI, load, read

FIELDS_DIR = os.environ.get("QD_PACK", os.path.join(OUT, "fields"))
POS = json.load(open(HERE / "positions.json"))
ROWS, COLS = np.mgrid[:1000, :1000].astype(float)
ELEMENTS_700 = ("C", "N", "O", "Al", "Si", "Cu", "Nb", "Sn")


def powers(x, y, order):
    """Terms of a polynomial in x and y, named like '1', 'x', 'xy', 'yyy'."""
    out = []
    for name in order:
        term = np.ones_like(x)
        for letter in name.strip("1"):
            term = term * (x if letter == "x" else y)
        out.append(term)
    return np.stack(out, -1)


def linear(T, dx=0.0):
    """AFM column and row at each image pixel for a linear map; NaN outside the AFM image."""
    M = np.array(T, float)
    inv = np.linalg.inv(M[:, :2])
    x = COLS + dx
    X = inv[0, 0] * (x - M[0, 2]) + inv[0, 1] * (ROWS - M[1, 2])
    Y = inv[1, 0] * (x - M[0, 2]) + inv[1, 1] * (ROWS - M[1, 2])
    out = (X < 0) | (Y < 0) | (X > 499) | (Y > 499)
    X[out] = np.nan
    Y[out] = np.nan
    return X, Y


def smooth(T, C, order):
    """The same for a linear map with a smooth correction: each AFM pixel is sent to the image, then the map is inverted by interpolation."""
    T = np.array(T)
    rows, cols = np.mgrid[:500, :500]
    u, v = cols.ravel(), rows.ravel()
    shift = powers(u / 500, v / 500, order) @ np.array(C)
    ax, ay = u + shift[:, 0], v + shift[:, 1]
    x = T[0, 0] * ax + T[0, 1] * ay + T[0, 2]
    y = T[1, 0] * ax + T[1, 1] * ay + T[1, 2]
    gy, gx = np.mgrid[:1000, :1000]
    A = LinearNDInterpolator(np.c_[x, y][::11], np.c_[u, v][::11])(gx, gy)
    return A[..., 0], A[..., 1]


def speed(w, h, um_per_s):
    return dict(speed_um_s=um_per_s, line_pitch_um=h / 500)


def quadrants(d):
    return {f"bsd_{k}": d["q"][i] for i, k in enumerate(("ne", "nw", "se", "sw"))}


def main(folder=FIELDS_DIR):
    os.makedirs(folder, exist_ok=True)
    info = {}

    def put(name, fast, slow, w, h, instruments, note):
        fast = {k: np.asarray(v, bool if k == "eds_ok" else "f4") for k, v in fast.items()}
        np.savez_compressed(os.path.join(folder, f"fast_{name}.npz"), **fast)
        if slow:
            np.savez_compressed(os.path.join(folder, f"slow_{name}.npz"), **{k: np.asarray(v, "f4") for k, v in slow.items()})
        info[name] = dict(
            width_um=w, height_um=h, px_um=[w / 1000, h / 1000], channels=sorted(fast), instruments=instruments, note=note
        )
        print("field ready:", name, flush=True)

    # brass: the element maps are placed on the dark hole, seen in both; the AFM drifts by 6 pixels towards the right side
    d = load("brass")
    i, j, n = POS["brass_eds"]["ijn"]
    up = lambda p: map_coordinates(
        read(BR + p).astype(float), [i + ROWS * n / 1000, j + COLS * n / 1000], order=1, mode="nearest"
    )
    X, Y = linear(POS["brass"]["T"], -6 * np.clip((COLS - 450) / 350, 0, 1))
    eds = {f"eds_{e}": up(f"EDS/eds_{e}_element_map.tif") for e in ("Cu", "Zn")}
    put(
        "brass",
        dict(se=d["se"], **quadrants(d), bsd_height_saved=d["sfs"], **eds),
        dict(height=d["h"] * 1e3, AX=X, AY=Y),
        27.8688,
        27.8688,
        dict(height=speed(24.01, 24.08, 24.0128)),
        "element maps: pixel 0.444 um, position uncertain by about 0.3 um",
    )

    # polymer
    for name, area in (("polymer_fine", "fine_area"), ("polymer_broad", "broad_area")):
        d = load(name)
        w = d["px"] * 1000
        X, Y = smooth(**POS[name])
        fast = dict(se=d["se"], **quadrants(d), bsd_height_saved=d["sfs"])
        if name == "polymer_fine":
            fast["se_15kV"] = read(PO + "fine_area/SEM_BSD_AFM/sem_se_15kV.tif")
            for p in sorted(glob.glob(os.path.join(ROOT, PO, "fine_area/EDS/element_map_*.tif"))):
                a = read(os.path.relpath(p, ROOT))
                at = [(ROWS - 2.5 + 0.5) * 0.09 - 0.5, (COLS + 0.5) * 0.09 - 0.5]
                fast["eds_" + p[:-4].split("_")[-1]] = map_coordinates(a, at, order=1, mode="nearest")
        both = lambda what: np.mean([read(f"{PO}{area}/SEM_BSD_AFM/fire_{what}_{t}.tif") for t in ("trace", "retrace")], 0)
        put(
            name,
            fast,
            dict(height=d["h"] * 1e3, stiffness=both("stiffness"), adhesion=both("adhesion"), AX=X, AY=Y),
            w,
            w,
            dict(height=speed(21.99, 22.01, 43.9776), stiffness=speed(21.99, 22.01, 10.9944)),
            (
                "se is 7.5 kV and lies up to 10 pixels to the right of the BSD images (not corrected)"
                if "fine" in name
                else "no EDS"
            ),
        )

    # wire, 60 um: the element maps are moved onto the SE image with a smooth map
    p = POS["wire_60um_eds"]
    X, Y = COLS - 27, ROWS - 10
    for _ in range(5):
        D = powers(X / 1e3, Y / 1e3, p["order"]) @ np.array(p["C"])
        X, Y = COLS - D[..., 0], ROWS - D[..., 1]
    ok = (X >= 0) & (Y >= 0) & (X <= 999) & (Y <= 999)
    move = lambda a: np.where(ok, map_coordinates(a, [Y, X], order=1, mode="nearest"), np.nan)
    A, B = linear(POS["wire_60um"]["T"])
    put(
        "wire_60um",
        dict(
            se=read(WI + "se_60um_4000px.tif").reshape(1000, 4, 1000, 4).mean((1, 3)),
            eds_ok=ok,
            **{f"eds_{k}": move(read(WI + f"eds_{k}_60um_1000px.tif")) for k in ("Cu", "Nb", "Sn", "Ta")},
        ),
        dict(
            height=read(WI + "afm_topography_retrace_20um_500px.tif") * 1e3,
            phase=read(WI + "afm_phase_retrace_20um_500px.tif"),
            AX=A,
            AY=B,
        ),
        60.0,
        60.0,
        dict(height=speed(20, 20, 24.0), phase=speed(20, 20, 24.0)),
        "scan speed not recorded, 24 um/s assumed as on the brass",
    )

    # wire, 700 um: no AFM
    maps = {f"eds_{k}": np.roll(read(WI + f"eds_{k}_700um_1000px.tif"), 1, 0) for k in ELEMENTS_700}
    se = read(WI + "se_700um_1000px.tif")
    put("wire_700um", dict(se=se, **maps), None, 700.0, 674.4252, {}, "no AFM; pixels are not square")
    json.dump(info, open(os.path.join(folder, "fields.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""Research helpers for the Ronchigram differential (shadow-shift) method."""
import numpy as np

LAM = 0.02507942208287545  # Å at 200 kV
NAMES = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "C3", "A3x", "A3y"]


def grad_basis(tx, ty):
    """d W / d theta for each of the 10 coefficients (Å), W in Å. Returns (10, 2, ...)."""
    t2 = tx * tx + ty * ty
    gx = [tx, tx, ty, 3 * tx * tx + ty * ty, 2 * tx * ty, tx * tx - ty * ty, 2 * tx * ty, t2 * tx,
          tx ** 3 - 3 * tx * ty * ty, 3 * tx * tx * ty - ty ** 3]
    gy = [ty, -ty, tx, 2 * tx * ty, tx * tx + 3 * ty * ty, -2 * tx * ty, tx * tx - ty * ty, t2 * ty,
          -3 * tx * tx * ty + ty ** 3, tx ** 3 - 3 * tx * ty * ty]
    return np.array([gx, gy]).swapaxes(0, 1)


def W(p, tx, ty):
    """aberration function in Å for coefficient vector p (Å)."""
    t2 = tx * tx + ty * ty
    b = [0.5 * t2, 0.5 * (tx * tx - ty * ty), tx * ty, t2 * tx, t2 * ty, (tx ** 3 - 3 * tx * ty * ty) / 3,
         (3 * tx * tx * ty - ty ** 3) / 3, 0.25 * t2 * t2, 0.25 * (tx ** 4 - 6 * tx * tx * ty * ty + ty ** 4),
         (tx ** 3 * ty - tx * ty ** 3)]
    return sum(pi * bi for pi, bi in zip(p, b))


def max_phase_error(p, ref=0.030):
    """scorer's metric: max |chi| inside ref (units of pi/4)."""
    r = (np.arange(1, 25) / 24) * ref
    ph = np.arange(72) / 72 * 2 * np.pi
    R, PH = np.meshgrid(r, ph)
    w = W(p, R * np.cos(PH), R * np.sin(PH))
    return np.abs(2 * np.pi / LAM * w).max() / (np.pi / 4)


def score_from_E(E):
    return 100 if E <= 1 else round(100 * np.exp(-(((E - 1) / 3) ** 2)))


# knob conversion: knobs dict -> p (Å).  vec(mag, ang, n)
def knobs_to_p(df_nm, cs_um, ab):
    d = np.deg2rad
    return np.array([
        df_nm * 10,
        ab["A1"] * 10 * np.cos(2 * d(ab["A1a"])), ab["A1"] * 10 * np.sin(2 * d(ab["A1a"])),
        ab["B2"] * 10 * np.cos(d(ab["B2a"])), ab["B2"] * 10 * np.sin(d(ab["B2a"])),
        ab["A2"] * 10 * np.cos(3 * d(ab["A2a"])), ab["A2"] * 10 * np.sin(3 * d(ab["A2a"])),
        cs_um * 1e4,
        ab["A3"] * 1e4 * np.cos(4 * d(ab["A3a"])), ab["A3"] * 1e4 * np.sin(4 * d(ab["A3a"])),
    ])


def mis_to_p(mis):
    return np.array([mis["df"] * 10, mis["A1"][0] * 10, mis["A1"][1] * 10, mis["B2"][0] * 10, mis["B2"][1] * 10,
                     mis["A2"][0] * 10, mis["A2"][1] * 10, mis["C3"] * 1e4, mis["A3"][0] * 1e4, mis["A3"][1] * 1e4])


def p_to_knobs(p):
    """p (Å) -> (defocus_nm, Cs_um, aberrations kwargs)."""
    def pol(x, y, n, sc):
        return (float(np.hypot(x, y) / sc), float((np.degrees(np.arctan2(y, x)) / n) % (360 / n)))
    return (p[0] / 10, p[7] / 1e4, dict(A1=pol(p[1], p[2], 2, 10), B2=pol(p[3], p[4], 1, 10),
                                         A2=pol(p[5], p[6], 3, 10), A3=pol(p[8], p[9], 4, 1e4)))

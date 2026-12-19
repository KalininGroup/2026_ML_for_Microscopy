"""Heat flow in a laser-heated TEM membrane. SI units everywhere; temperatures are rises above the mount.

Three descriptions of the same experiment, from simple to complete:
  lumped()        one temperature, C dT/dt = P - G T            (the balance suggested by the challenge)
  window_series() uniform sheet in a rectangular window, elliptical Gaussian beam: exact series, used for checks
  Membrane        film over a hole, resting on a perforated nitride membrane with a contact resistance in between
"""
import numpy as np
from scipy.linalg import eigh
from scipy.special import exp1

SIGMA = 5.670e-8
SQUARE_TO_DISC = 1.0787      # a square of half side a conducts from its centre like a disc of radius 1.0787 a


def lumped(t, pulse, P, C, G):
    """One-temperature heat balance: rise during the pulse, exponential cooling after it."""
    tau = C / G
    on = np.minimum(t, pulse)
    return P / G * (1 - np.exp(-on / tau)) * np.exp(-np.clip(t - pulse, 0, None) / tau)


def gauss_sheet_transient(t, P, kd, D, w):
    """Exact centre rise of an infinite sheet, Gaussian beam of 1/e2 radius w."""
    return P / (4 * np.pi * kd) * np.log(1 + 8 * D * t / w**2)


def gauss_disc_steady(P, kd, w, R):
    """Exact centre rise of a disc with a cold rim at R."""
    u = 2 * R**2 / w**2
    return P / (4 * np.pi * kd) * (np.log(u) + np.euler_gamma + exp1(u))


def window_series(x, y, t, P, kd, Cd, wx, wy, half, n=400):
    """Exact rise at (x, y) from the window centre, time t after switch-on (inf = steady). Cold square frame."""
    L = 2 * half
    m = np.arange(1, n + 1) * np.pi / L
    sx, sy = np.sin(m * half) * np.exp(-(m * wx)**2 / 8), np.sin(m * half) * np.exp(-(m * wy)**2 / 8)
    lam = kd * (m[:, None]**2 + m[None, :]**2)
    grow = 1.0 if np.isinf(t) else 1 - np.exp(-lam * t / Cd)
    q = 4 * P / L**2 * sx[:, None] * sy[None, :] / lam * grow
    return np.sin(m * (x + half)) @ q @ np.sin(m * (y + half))


class Membrane:
    """Radial two-temperature model, solved by eigenvectors (exact in time for constant power).

    Film: everywhere, r = 0 .. R. Nitride: only outside the central hole, r = a .. R, with the other holes of the
    array averaged (porosity f). Film and nitride exchange heat through the contact conductance h. Rim at mount temperature.
    Optional "flake": the crystal ends at this radius; beyond it the film has kd_out and absorbs A_out.
    """

    def __init__(self, p, n_hole=25, n_out=110):
        a, R, w, f = p["hole"], p["R"], p["w"], p["porosity"]
        e = np.concatenate([np.linspace(0, a, n_hole + 1), np.geomspace(a, R, n_out + 1)[1:]])
        area = np.pi * np.diff(e**2)
        r = 0.5 * (e[1:] + e[:-1])
        n, s = len(r), n_hole                       # nitride nodes start at cell s
        N = n + (n - s)
        K, M, q = np.zeros((N, N)), np.zeros(N), np.zeros(N)
        kf = np.where(r < a, p["kd_film_free"], p["kd_film_sup"])
        A = np.where(r < a, p["A_film"], p["A_film"] * p["support_factor"])
        if "flake" in p:
            kf, A = np.where(r < p["flake"], kf, p["kd_out"]), np.where(r < p["flake"], A, p["A_out"] * p["support_factor"])
        ks = p["k_sin"] * p["d_sin"] * (1 - f) / (1 + f)

        def link(i, j, g):
            K[i, i] += g; K[j, j] += g; K[i, j] -= g; K[j, i] -= g

        for i in range(n - 1):                      # conduction between neighbouring rings (series of two half cells)
            geo = 2 * np.pi * e[i + 1]
            link(i, i + 1, geo / ((e[i + 1] - r[i]) / kf[i] + (r[i + 1] - e[i + 1]) / kf[i + 1]))
            if i >= s:
                link(n + i - s, n + i + 1 - s, geo * ks / (r[i + 1] - r[i]))
        K[n - 1, n - 1] += 2 * np.pi * R * kf[-1] / (R - r[-1])
        K[-1, -1] += 2 * np.pi * R * ks / (R - r[-1])
        beam = np.exp(-2 * e[:-1]**2 / w**2) - np.exp(-2 * e[1:]**2 / w**2)      # share of the beam in each ring
        q[:n] = beam * A
        M[:n] = p["Cd_film"] * area
        for i in range(s, n):
            link(i, n + i - s, p["h"] * (1 - f) * area[i])
            q[n + i - s] = beam[i] * p["A_sin"] * (1 - f)
            M[n + i - s] = p["c_sin"] * p["rho_sin"] * p["d_sin"] * (1 - f) * area[i]
        K[np.arange(N), np.arange(N)] += np.r_[np.zeros(n), 8 * p["emiss"] * SIGMA * p["T_rad"]**3 * (1 - f) * area[s:]]
        self.r, self.n, self.s, self.K, self.M, self.q, self.area = r, n, s, K, M, q, area
        self.lam, V = eigh(K / np.sqrt(M[:, None] * M[None, :]))
        self.V = V / np.sqrt(M[:, None])
        self.amp = self.V.T @ q / self.lam
        self.absorbed = q.sum()

    def rise(self, t, pulse=np.inf, P=1.0):
        """Temperature rise of all nodes at time t, for power P switched on at 0 and off at `pulse`."""
        on = min(t, pulse)
        g = 1.0 if np.isinf(on) else 1 - np.exp(-self.lam * on)
        if t > pulse:
            g = g * np.exp(-self.lam * (t - pulse))
        return P * (self.V @ (self.amp * g))

    def centre(self, t, pulse=np.inf, P=1.0):
        return np.array([self.rise(x, pulse, P)[0] for x in np.atleast_1d(t)])

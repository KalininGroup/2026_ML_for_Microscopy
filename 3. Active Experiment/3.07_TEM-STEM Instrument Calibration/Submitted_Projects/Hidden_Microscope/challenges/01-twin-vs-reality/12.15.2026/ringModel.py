import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    nominal_params = {
        'camera_length': 1000 # mm
    }


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Handcrafted Ellipse Parameters

    $R_{\text{hkl}} = sr_{\text{hkl}} + \epsilon \cos 2(\theta - \phi)$
    """)


@app.cell
def _():
    import numpy as np, matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter, maximum_filter
    from scipy.optimize import least_squares

    im = np.load("data/mystery-A/diffraction_au.npz")["pattern"].astype(float)
    c = (np.array(im.shape) - 1) / 2
    g = np.sqrt([3, 4, 8, 11, 12, 16, 19, 20]) / 4.0782 / 0.00685323  # nominal radii, px

    lg = np.log1p(im)
    dog = gaussian_filter(lg, 2) - gaussian_filter(lg, 8)
    pk = np.argwhere((dog == maximum_filter(dog, 11)) & (dog > 0.6))
    pk = pk[(np.linalg.norm(pk - c, axis=1) > 45) & (pk.min(1) > 5) & (pk.max(1) < 250)]

    yy, xx = np.mgrid[-5:6, -5:6]
    sm = gaussian_filter(im, 0.7)
    def refine(p):  # sub-pixel centroid
        w = sm[p[0]-5:p[0]+6, p[1]-5:p[1]+6]
        w = np.clip(w - np.median(w), 0, None) * (np.hypot(yy, xx) <= 5)
        return p + np.array([(w*yy).sum(), (w*xx).sum()]) / w.sum()

    y, x = (np.array([refine(p) for p in pk]) - c).T
    r, t = np.hypot(x, y), np.arctan2(y, x)

    def stretch(q, t):
        return q[0] * (1 + (q[1]*np.cos(2*t) + q[2]*np.sin(2*t)) / 2)

    def res(q):
        d = r - g[:, None] * stretch(q, t)
        return d[np.abs(d).argmin(0), np.arange(len(r))]

    fits = [least_squares(res, [s, u, v], loss="cauchy", f_scale=0.7)
            for s in np.arange(0.92, 1.09, 0.01) for u in (-0.02, 0, 0.02) for v in (-0.02, 0, 0.02)]
    q = min((f for f in fits if np.hypot(*f.x[1:]) <= 0.04), key=lambda f: f.cost).x

    camLCal, ellip = q[0], np.hypot(q[1], q[2])
    ellipAng = np.degrees(np.arctan2(q[2], q[1])) / 2
    print(camLCal, ellip, ellipAng)

    tt = np.linspace(0, 2*np.pi, 500)
    plt.imshow(lg, cmap="gray")
    for gi in g[:3]:
        rr = gi * stretch(q, tt)
        plt.plot(c[1] + rr*np.cos(tt), c[0] + rr*np.sin(tt), "--", lw=0.8)
    plt.scatter(c[1] + x, c[0] + y, alpha=0.1)
    plt.show()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()

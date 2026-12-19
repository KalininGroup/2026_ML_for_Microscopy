from predict import np, predict
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

y, x = np.mgrid[:103, :135]
for dx, dy in [(0, 0), (0.27, -0.32), (-0.39, 0.18)]:
    truth = np.array(
        [
            [19, 23],
            [43, 24],
            [67, 25],
            [91, 26],
            [115, 27],
            [29, 51],
            [53, 52],
            [77, 53],
            [101, 54],
            [41, 78],
            [65, 79],
            [89, 80],
        ]
    ) + [dx, dy]
    im = sum(
        np.exp(-0.5 * ((x - a) ** 2 / 3.2**2 + (y - b) ** 2 / 2.9**2)) for a, b in truth
    )
    rows = predict(im, 0.099172)
    assert len(rows) == len(truth) and all(r[3] == "fit" and not r[4] for r in rows), (
        rows
    )
    for stage, tol in enumerate((0.65, 0.55, 0.12)):
        P = np.array([r[stage] for r in rows])
        u, v = linear_sum_assignment(cdist(P, truth))
        d = P[u] - truth[v]
        m = np.linalg.norm(d, axis=1).max()
        print(
            "shift",
            dx,
            dy,
            "stage",
            stage,
            "max radial px",
            m,
            "mean signed xy",
            d.mean(0),
            flush=True,
        )
        assert m < tol
assert not predict(np.zeros((80, 91)), 0.099172)
print("origin OK")

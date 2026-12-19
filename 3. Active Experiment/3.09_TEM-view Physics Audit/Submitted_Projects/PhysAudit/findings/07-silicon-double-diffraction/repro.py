"""Public SAED and independent CPU multislice. Use --write to regenerate saved evidence."""

from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

HERE = Path(__file__).resolve().parent
vendor = HERE.parents[1] / "data/vendor"
sys.path.insert(
    0, str(os.environ.get("TEMVIEW_KIT", vendor / "TEM-view-hackathon-2026/kit"))
)
os.environ.setdefault("TEMVIEW_ROOT", str(vendor / "TEM-view"))
with redirect_stdout(sys.stderr):
    import temview_kit as tk

A = 5.431
THICKNESSES = (20, 50, 100)


def multislice(nm, g, steps):
    import abtem
    from ase.lattice.cubic import Diamond

    cell = Diamond(
        symbol="Si", latticeconstant=A, directions=[[1, -1, 0], [0, 0, -1], [1, 1, 0]]
    )
    n = round(nm * 10 / cell.cell[2, 2])
    sample = cell * (1, 1, n)
    # Centre atomic planes between slice boundaries.
    dz = cell.cell[2, 2] / steps
    sample.positions[:, 2] += dz / 2
    potential = abtem.Potential(
        sample,
        gpts=(g, g),
        slice_thickness=dz + 1e-8,
        projection="infinite",
        parametrization="lobato",
        device="cpu",
    )
    wave = abtem.PlaneWave(energy=200e3, device="cpu").multislice(potential, lazy=False)
    intensity = np.abs(np.fft.fft2(wave.array) / wave.array.size) ** 2
    i111 = np.mean([intensity[i, j] for i in (-1, 1) for j in (-1, 1)])
    ratio = np.mean([intensity[0, j] for j in (-2, 2)]) / i111
    assert 0.95 < intensity.sum() < 1.01
    return float(ratio), float(sample.cell[2, 2] / 10), float(intensity.sum())


def measure(tem, nm, length):
    tem.set(
        mode="diff",
        specimen="si",
        kV=200,
        thickness_nm=nm,
        camera_length_mm=length,
        holder="room",
        realistic=False,
    )
    tem.set(zone_axis=[1, 1, 0])
    shot = tem.acquire()
    assert "[110]" in tem.state()["specimen_name"]
    p = shot.arrays["pattern"].astype(float)
    k = shot.meta["calibration"]["k_per_px_invA"]
    y, x = np.indices(p.shape) - (np.array(p.shape)[:, None, None] - 1) / 2
    d = 1 / (A * k)
    # Pattern x axis is [001], y axis is [1 -1 0]. Use geometry, never fit a missing spot.
    radii = (3, 5, 7)

    def integrate(u, v, r):
        q = np.hypot(x - d * u, y - d * np.sqrt(2) * v)
        assert max(abs(u * d), abs(v * d * np.sqrt(2))) + r + 5 < min(p.shape) / 2
        bg = np.median(p[(q > r + 2) & (q < r + 5)])
        return float((p[q <= r] - bg).sum())

    out = []
    for r in radii:
        i111 = np.mean([integrate(i, j, r) for i in (-1, 1) for j in (-1, 1)])
        assert i111 > 0 and d > 2 * r + 5
        i002 = np.mean([integrate(i, 0, r) for i in (-2, 2)])
        i220 = np.mean([integrate(0, i, r) for i in (-2, 2)])
        bg = np.mean([integrate(i, 0.5, r) for i in (-1, 1)])
        out.append(
            dict(
                radius_px=r,
                ratio=float(i002 / i111),
                allowed=float(i220 / i111),
                off_site=float(bg / i111),
            )
        )
    return dict(nm=nm, camera_mm=length, k_inv_A_per_px=k, integrals=out)


def main():
    with redirect_stdout(sys.stderr):
        tem = tk.connect()
    rows = [
        measure(tem, nm, length) for nm in THICKNESSES for length in (750, 1000, 1300)
    ]
    tem.close()
    if "--check-fix" in sys.argv:
        refs = {
            r["nm"]: r["reference"]
            for r in json.loads((HERE / "data.json").read_text())
        }
    else:
        refs = {}
        for nm in THICKNESSES:
            coarse, _, low = multislice(nm, 128, 4)
            fine, actual, high = multislice(nm, 192, 8)
            refs[nm] = dict(
                coarse=coarse,
                fine=fine,
                actual_nm=actual,
                coarse_flux=low,
                fine_flux=high,
            )
            assert min(coarse, fine) > 0.1 and 0.93 < coarse / fine < 1.07
    for row in rows:
        ref = row["reference"] = refs[row["nm"]]
        for m in row["integrals"]:
            if "--check-fix" in sys.argv:
                relative = m["ratio"] / ref["fine"]
                assert 0.1 < relative < 10, m
            else:
                assert abs(m["ratio"]) < ref["fine"] / 100, m
    print(json.dumps(rows, indent=2))
    if "--write" in sys.argv and "--check-fix" not in sys.argv:
        (HERE / "data.json").write_text(json.dumps(rows, indent=2) + "\n")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for i, nm in enumerate(THICKNESSES):
            values = [
                m["ratio"] for row in rows if row["nm"] == nm for m in row["integrals"]
            ]
            ax.scatter(
                np.linspace(i - 0.09, i + 0.09, len(values)),
                values,
                color="#bd4c23",
                s=27,
                label="TEM-view · 9 integrations" if not i else None,
            )
        for key, label, marker, color in [
            ("coarse", "abTEM · 128²", "s", "#006f6a"),
            ("fine", "abTEM · 192²", "o", "#152e52"),
        ]:
            ax.scatter(
                range(3),
                [refs[n][key] for n in THICKNESSES],
                s=90 if key == "coarse" else 45,
                label=label,
                marker=marker,
                color=color,
                facecolors="none" if key == "coarse" else color,
            )
        ax.set(
            yscale="log",
            xticks=range(3),
            xticklabels=THICKNESSES,
            xlabel="Nominal thickness (nm)",
            ylabel="Integrated intensity ratio  002 / 111",
            title="Silicon [110] at 200 kV   ·   double diffraction",
        )
        ax.grid(axis="y", alpha=0.22)
        ax.legend(loc="center left", frameon=False)
        fig.savefig(HERE / "figure.png", dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()

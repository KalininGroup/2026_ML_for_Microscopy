"""Per-volume physics: is the expert's optimum the setting with the most mid-frequency power,
and what does one lattice step do to the image?

    python -m pdafas.physics --tables results_cv5/tables_v2 --data ~/SEM-FASTGym/data/sem_fastgym_v1 \
        --episodes results_cv5/episodes --out final

For every volume this measures, from the log power spectrum (8 angles x 8 radial bands):
  * where the setting with the highest mean log power in a band lies relative to the expert
    optimum, for every candidate band and for a high/low ratio;
  * the one-step contrast along focus / stigX / stigY at the expert optimum, bands [2,5):
        C_axis = S(0) - mean(S(+e_axis), S(-e_axis))     (natural-log power units)
  * the number of strict 3-D local maxima of mid-band power on the recorded lattice
    (bands [3,6), 6-neighbour), i.e. how many places a greedy +-1 climb can get stuck;
  * the volume's step size relative to the step the SEM-FASTGym authors' own controller would
    use at that magnification (power law in scripts/afas_rl_v2.py::resolve_step_dac).
If episode CSVs are given, it joins each method's per-volume success.

Outputs: physics_per_volume.csv, band_table.md and step_regimes.png.
"""

from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .features import DEFAULT
from .model import load_table
from .physctrl import CANDIDATE_BANDS

MID = (2, 5)                        # band used for the contrast columns
CLIMB = (3, 6)                      # band the per-fold selection picks in 4 of 5 folds
HI, LO = slice(4, 8), slice(0, 2)      # the naive hill-climb baseline's measure (baselines._sharpness)

# Step-vs-magnification power law of the SEM-FASTGym authors' deployment controller
# (scripts/afas_rl_v2.py, calibrated for the Hitachi SU7000): DAC units per lattice step.
_FOCUS_POW = (183.40371332855995, 0.6584962500721168)
_STIG_POW = (156.13890309516043, 0.5584962500721166)
_STEP_CLIP = (8.0, 120.0)


def law_step(mag):
    """(focus, stig) DAC step the authors' controller uses at magnification ``mag``."""
    k = float(mag) / 1000.0
    return tuple(float(np.clip(a * k ** (-b), *_STEP_CLIP)) for a, b in (_FOCUS_POW, _STIG_POW))


def midband(f, band=MID):
    return float(f.reshape(DEFAULT.n_angles, DEFAULT.n_bands)[:, band[0]:band[1]].mean())


def hilo(f):
    s = f.reshape(DEFAULT.n_angles, DEFAULT.n_bands)
    return float(s[:, HI].mean() - s[:, LO].mean())


def recorded(lut, half):
    return {o: i for o, i in lut.items() if all(abs(o[a]) <= half[a] for a in range(3))}


def n_local_maxima(S):
    """Settings strictly higher than all of their recorded +-1 neighbours."""
    n = 0
    for o, s in S.items():
        nb = []
        for a in range(3):
            for d in (1, -1):
                q = list(o)
                q[a] += d
                nb.append(S.get(tuple(q)))
        n += all(v is None or v < s for v in nb)
    return n


def volume_stats(tables, vid):
    lut, F, half = load_table(tables, vid)
    rec = recorded(lut, half)
    S = {o: midband(F[i]) for o, i in rec.items()}
    s0 = S[(0, 0, 0)]
    contrast = []
    for a in range(3):
        e = [0, 0, 0]
        e[a] = 1
        nb = [S.get(tuple(e)), S.get(tuple(-v for v in e))]
        contrast.append(s0 - float(np.mean([v for v in nb if v is not None])))
    best = max(S, key=S.get)
    H = {o: hilo(F[i]) for o, i in rec.items()}
    best_hl = max(H, key=H.get)
    climb = {o: midband(F[i], CLIMB) for o, i in rec.items()}
    best_climb = max(climb, key=climb.get)
    row = {
        "hilo_sharpest_offset": best_hl, "expert_is_hilo_sharpest": best_hl == (0, 0, 0),
        "hilo_sharpest_distance": sum(abs(v) for v in best_hl),
        "volume_id": vid, "half": half[0],
        "C_focus": contrast[0], "C_stigX": contrast[1], "C_stigY": contrast[2],
        "C_min": min(contrast),
        "sharpest_offset": best, "sharpest_distance": sum(abs(v) for v in best),
        "expert_is_sharpest": best == (0, 0, 0),
        "sharpest_offset_b3_6": best_climb, "n_local_maxima_b3_6": n_local_maxima(climb),
    }
    for band in CANDIDATE_BANDS:
        b = max(rec, key=lambda o: midband(F[rec[o]], band))
        row[f"_hit_{band[0]}_{band[1]}"] = b == (0, 0, 0)
        row[f"_dist_{band[0]}_{band[1]}"] = sum(abs(v) for v in b)
    return row


def per_volume_success(ep_dir):
    out = defaultdict(dict)
    for f in sorted(glob.glob(str(Path(ep_dir) / "*_fold*.csv"))):
        method = Path(f).stem.rsplit("_fold", 1)[0]
        acc = defaultdict(list)
        with open(f) as fh:
            for row in csv.DictReader(fh):
                acc[row["volume_id"]].append(int(row["success"]))
        for v, s in acc.items():
            out[method][v] = float(np.mean(s))
    return out


def regimes_figure(tables, out, cases=(("vol_01", 1, "smooth peak (60-DAC stig steps)"),
                                      ("vol_13", 1, "spike on a plateau (180-DAC stig steps at 25,000\u00d7)"),
                                      ("vol_10", 1, "shallow peak (60-DAC stig steps at 3,500\u00d7)")), band=CLIMB):
    """Mid-band power along one axis through the expert optimum, for contrasting volumes."""
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for (vid, axis, label), c in zip(cases, ("#257de0", "#f47230", "#00b894")):
        p = Path(tables) / f"{vid}.npz"
        if not p.is_file():
            continue
        lut, F, half = load_table(tables, vid)
        xs, ys = [], []
        for s in range(-half[axis], half[axis] + 1):
            o = [0, 0, 0]
            o[axis] = s
            xs.append(s)
            ys.append(midband(F[lut[tuple(o)]], band))
        ys = np.array(ys) - ys[half[axis]]
        ax.plot(xs, ys, marker="o", ms=6, color=c, lw=2, label=f"{vid}: {label}")
    ax.axvline(0, color="0.8", lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("stigmator X offset from the expert optimum (lattice steps)")
    ax.set_ylabel("mid-band log power\nrelative to the optimum")
    ax.set_title("One lattice step is a different physical step in each volume")
    ax.legend(frameon=False, fontsize=8, loc="lower center")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(Path(out) / "step_regimes.png", dpi=170)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--episodes", default=None)
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    tables, out = Path(a.tables).expanduser(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with open(Path(a.data).expanduser() / "volumes.csv") as fh:
        for row in csv.DictReader(fh):
            manifest[row["volume_id"]] = row
    vids = sorted(p.stem for p in tables.glob("vol_*.npz"))
    rows = []
    for v in vids:
        r = volume_stats(tables, v)
        m = manifest.get(v, {})
        r.update({"step_dz_dac": m.get("step_dz_dac"), "step_stig_dac": m.get("step_dsx_dac"),
                  "magnification": m.get("magnification_x") or ""})
        if r["magnification"]:
            lz, ls = law_step(r["magnification"])
            r["step_over_law_focus"] = round(float(r["step_dz_dac"]) / lz, 2)
            r["step_over_law_stig"] = round(float(r["step_stig_dac"]) / ls, 2)
        rows.append(r)
    succ = per_volume_success(a.episodes) if a.episodes else {}
    for r in rows:
        for meth, d in succ.items():
            if r["volume_id"] in d:
                r[f"success_{meth}"] = d[r["volume_id"]]

    n = len(rows)
    band_lines = ["| sharpness measure | expert optimum is its maximum | mean distance of the maximum (steps) |", "|---|---|---|"]
    for band in CANDIDATE_BANDS:
        hits = sum(r[f"_hit_{band[0]}_{band[1]}"] for r in rows)
        dist = np.mean([r[f"_dist_{band[0]}_{band[1]}"] for r in rows])
        band_lines.append(f"| mean log power, radial bands [{band[0]},{band[1]}) | {hits}/{n} | {dist:.2f} |")
    n_hl = sum(r["expert_is_hilo_sharpest"] for r in rows)
    band_lines.append(f"| high/low ratio, bands [4,8) minus [0,2) (the naive baseline's measure) | {n_hl}/{n} | "
                      f"{np.mean([r['hilo_sharpest_distance'] for r in rows]):.2f} |")
    (out / "band_table.md").write_text("\n".join(band_lines) + "\n")
    print("\n".join(band_lines))

    keys = sorted({k for r in rows for k in r if not k.startswith("_")}, key=lambda k: (not k.startswith("volume"), k))
    with (out / "physics_per_volume.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("median one-step contrast (ln power): focus %.3f  stigX %.3f  stigY %.3f" % tuple(
        np.median([r[k] for r in rows]) for k in ("C_focus", "C_stigX", "C_stigY")))
    print(f"{'vol':7s} {'dz':>4s} {'dstig':>5s} {'mag':>6s} {'xlawZ':>5s} {'xlawS':>5s} {'C_f':>6s} {'C_x':>6s} {'C_y':>6s} "
          f"{'nmax':>4s} sharpest    " + " ".join(f"{m[:9]:>9s}" for m in sorted(succ)))
    for r in rows:
        print(f"{r['volume_id']:7s} {r['step_dz_dac']:>4s} {r['step_stig_dac']:>5s} {str(r['magnification']):>6s} "
              f"{str(r.get('step_over_law_focus', '')):>5s} {str(r.get('step_over_law_stig', '')):>5s} "
              f"{r['C_focus']:6.3f} {r['C_stigX']:6.3f} {r['C_stigY']:6.3f} {r['n_local_maxima_b3_6']:4d} "
              f"{str(r['sharpest_offset_b3_6']):11s} " +
              " ".join(f"{r.get('success_' + m, float('nan')):9.2f}" for m in sorted(succ)))

    regimes_figure(tables, out)
    print(f"wrote {out / 'physics_per_volume.csv'}, {out / 'band_table.md'} and {out / 'step_regimes.png'}")


if __name__ == "__main__":
    main()

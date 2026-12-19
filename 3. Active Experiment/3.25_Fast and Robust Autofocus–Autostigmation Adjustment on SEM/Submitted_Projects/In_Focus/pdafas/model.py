"""Feature tables, training and the jump controller for phase-diversity AFAS.

Controller in one paragraph: from the current setting, take one image a little over
focus and one a little under focus (the probes), turn the three spectra into
specimen-free log-ratios, let three small gradient-boosted classifiers read off the
current (focus, stigX, stigY) error in lattice steps, and JUMP straight to the
predicted optimum. Every image counts as one step, whatever the jump size. Stop at
once when the model is confident; otherwise probe once more from the new setting.
"""

from __future__ import annotations

import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from sem_fastgym import SEMSimulator, evaluate_controller

from .features import DEFAULT, SpectrumConfig, log_spectrum, probe_vector

# Probe sets, as (dz, dx, dy) lattice offsets from the current setting. The open-world
# margin is 2, so every probe taken from a recorded setting is legal.
PROBE_SETS = {
    "z": ((2, 0, 0), (-2, 0, 0)),
    "zxy": ((2, 0, 0), (-2, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)),
}
PROBES = PROBE_SETS["z"]
REACH = (2, 1, 1)         # tables cover every setting any probe set can reach from a recorded one


# --------------------------------------------------------------------------- #
# Feature tables: one log-spectrum per lattice point (plus the synthesized
# open-world layers the probes can reach from the edge of a recorded volume)
# --------------------------------------------------------------------------- #

def _table_for_volume(args) -> str:
    root, vid, out_dir, reach, cfg = args
    rz, rx, ry = reach
    out = Path(out_dir) / f"{vid}.npz"
    if out.is_file():
        return vid
    sim = SEMSimulator(root, volume_id=vid, open_world_margin=max(2, *reach))
    gi = sim._get_grid_images(vid)
    hz, hx, hy = gi.half
    offs, feats = [], []
    for z in range(-hz - rz, hz + rz + 1):
        for x in range(-hx - rx, hx + rx + 1):
            for y in range(-hy - ry, hy + ry + 1):
                d = (z, x, y)
                if gi.inside(d):
                    img = gi.image(d)
                else:
                    img, _ = sim._get_synth(vid).frame(d)
                offs.append(d)
                feats.append(log_spectrum(img, cfg))
    tmp = Path(out).with_name(Path(out).stem + ".partial.npz")   # write, then rename: an interrupted
    np.savez_compressed(                                         # build never leaves a truncated table
        tmp,
        offsets=np.array(offs, np.int16),
        feats=np.array(feats, np.float32),
        half=np.array(gi.half, np.int16),
    )
    tmp.replace(out)
    return vid


def build_tables(root, volumes, out_dir, *, reach=REACH,
                 cfg: SpectrumConfig = DEFAULT, workers=4) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [v for v in volumes if not (out_dir / f"{v}.npz").is_file()]
    if not todo:
        return
    t0 = time.time()
    jobs = [(str(root), v, str(out_dir), reach, cfg) for v in todo]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for i, vid in enumerate(ex.map(_table_for_volume, jobs), 1):
                print(f"  features {vid} ({i}/{len(jobs)}, {time.time() - t0:.0f}s)", flush=True)
    else:
        for i, j in enumerate(jobs, 1):
            print(f"  features {_table_for_volume(j)} ({i}/{len(jobs)})", flush=True)


def load_table(tables_dir, vid):
    z = np.load(Path(tables_dir) / f"{vid}.npz")
    lut = {tuple(int(v) for v in o): i for i, o in enumerate(z["offsets"])}
    return lut, z["feats"], tuple(int(v) for v in z["half"])


def training_set(tables_dir, volumes, probes=PROBES):
    X, Y = [], []
    for vid in volumes:
        lut, F, half = load_table(tables_dir, vid)
        for (z, x, y), i in lut.items():
            if abs(z) > half[0] or abs(x) > half[1] or abs(y) > half[2]:
                continue                  # only recorded points are start/label points
            try:
                pf = [F[lut[(z + a, x + b, y + c)]] for a, b, c in probes]
            except KeyError:
                continue
            X.append(probe_vector(F[i], pf))
            Y.append((z, x, y))
    return np.array(X, np.float32), np.array(Y, np.int16)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

def fit_models(X, Y, seed=0, max_iter=300):
    models = []
    for axis in range(3):
        m = HistGradientBoostingClassifier(
            max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=20, random_state=seed,
        )
        m.fit(X, Y[:, axis])
        models.append(m)
    return models


class PDController:
    """``controller(sim)`` for sem_fastgym.evaluate_controller."""

    def __init__(self, models, *, probes=PROBES, tau=None, max_rounds=4,
                 cfg: SpectrumConfig = DEFAULT):
        self.models = models
        self.probes = tuple(probes)
        self.tau = tau                # None = always verify with a second probe round
        self.max_rounds = max_rounds
        self.cfg = cfg

    def estimate(self, f_cur, probe_feats):
        x = probe_vector(f_cur, probe_feats)[None, :]
        off, conf = [], 1.0
        for m in self.models:
            p = m.predict_proba(x)[0]
            k = int(np.argmax(p))
            off.append(int(m.classes_[k]))
            conf *= float(p[k])
        return tuple(off), conf

    def coarse_jump(self, sim):
        """One round only: probes, then jump to the predicted optimum. Does not stop."""
        f0 = log_spectrum(sim.image, self.cfg)          # start image (already acquired)
        probe_feats = [
            log_spectrum(sim.acquire(a, b, c), self.cfg) for a, b, c in self.probes
        ]
        off, _ = self.estimate(f0, probe_feats)
        sim.acquire(-off[0], -off[1], -off[2])          # jump (or return to start) = 1 image
        return off

    def __call__(self, sim):
        pos = (0, 0, 0)
        f_cur = log_spectrum(sim.image, self.cfg)
        for _ in range(self.max_rounds):
            probe_feats = [
                log_spectrum(sim.acquire(pos[0] + a, pos[1] + b, pos[2] + c), self.cfg)
                for a, b, c in self.probes
            ]
            off, conf = self.estimate(f_cur, probe_feats)
            target = (pos[0] - off[0], pos[1] - off[1], pos[2] - off[2])
            f_cur = log_spectrum(sim.acquire(*target), self.cfg)   # jump (or return) = 1 image
            pos = target
            if off == (0, 0, 0) or (self.tau is not None and conf >= self.tau):
                break
        sim.stop()


def _score(s):
    return s["exact_success"] - 0.002 * s["mean_steps"]   # success first, steps break ties


def train_bundle(root, tables_dir, train_vols, out_path, *, probes=PROBES, calibrate=True, seed=0,
                 cal_starts=48, taus=(None, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5)):
    """Fit on train_vols; choose the stop threshold tau on an inner hold-out of train_vols."""
    out_path = Path(out_path)
    if out_path.is_file():
        return pickle.loads(out_path.read_bytes())
    info = {"train_vols": list(train_vols), "probes": [list(p) for p in probes]}
    tau = None
    if calibrate and len(train_vols) >= 6:
        rng = np.random.default_rng(seed)
        vols = list(train_vols)
        rng.shuffle(vols)
        n_cal = max(2, len(vols) // 5)
        cal, inner = sorted(vols[:n_cal]), sorted(vols[n_cal:])
        X, Y = training_set(tables_dir, inner, probes)
        models = fit_models(X, Y, seed)
        grid = []
        for t in taus:
            s = evaluate_controller(PDController(models, probes=probes, tau=t), root, volumes=cal,
                                    max_starts_per_volume=cal_starts, seed=seed, mode="simulator")
            grid.append({"tau": t, "exact_success": s["exact_success"], "mean_steps": s["mean_steps"]})
            print(f"    tau={t}: success={s['exact_success']:.3f} steps={s['mean_steps']:.2f}", flush=True)
        best = max(grid, key=_score)
        tau = best["tau"]
        info.update({"calibration_vols": cal, "tau_grid": grid})
    X, Y = training_set(tables_dir, train_vols, probes)
    models = fit_models(X, Y, seed)
    bundle = {"models": models, "tau": tau, "info": info, "n_train": int(len(X)), "probes": tuple(probes)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pickle.dumps(bundle))
    (out_path.with_suffix(".json")).write_text(json.dumps({**info, "tau": tau, "n_train": int(len(X))}, indent=2))
    return bundle

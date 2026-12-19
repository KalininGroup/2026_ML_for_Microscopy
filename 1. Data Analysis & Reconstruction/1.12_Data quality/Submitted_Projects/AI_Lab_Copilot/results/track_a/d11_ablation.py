"""What each input family of the tip alarm is worth, and what dropping the line number and the fixed line 103 costs.

    F:/Anaconda/envs/microhack/python.exe results/track_a/d11_ablation.py [--quick]     (resumable: one json line per variant)

Reference `ref`: model C's recipe on fewer rows (300 trees, every 20th line of the present and the mixed training scans)
without the line-number inputs y, n_info, info_frac. Each variant refits the detection trees with one family hidden. Level
per variant: 5 % false alarms over official and mixed clean scans, one half each. Scored on the choosing lists (tune,
tune_sparse, mix_choose); no final list and no official val is read. `ref1`, `ref2`: the reference on other rows, so their
spread is the refit noise. `warm`: ref with the warm-up below in place of line 103; `lines`: ref plus the line-number inputs.

Warm-up: p is multiplied by 1 - exp(-(lines seen - LAG) / 32): the detector compares averages over 32 lines with a
reference LAG = 48 lines back, so before that it has nothing to compare with.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import d7_sparse as s7  # first: sets the DLL folder
from d7_sparse import d, np, is_sparse

te = d.te
LINES = ("y", "n_info", "info_frac")
STATS = {s: tuple(n for n in te.NAMES if n.endswith(f":{s}")) for s in te.PER_DROP}
FAMILIES = {**{f"stat {s}": v for s, v in STATS.items()},
            "drop over 2 steps": tuple(n for n in te.NAMES if n.startswith("drop2_")), "drop over 1 step": tuple(n for n in te.NAMES if n.startswith("drop1_")),
            "top against valley": tuple(n for n in te.NAMES if n.startswith("asym_")),
            "number of tops": ("n_tops", "n_tops_e32", "n_tops_e32_e128"),
            "line-to-line steps up and down": ("up_innov", "down_innov", "up_recent", "down_recent", "up_e32", "down_e32"),
            "trace against retrace": ("para_e32_e128",),
            "double image": ("ghost", "ghost_rho", "ghost_rise", "ghost_du", "ghost_dv", "ghost_steady"),
            "relief and noise level": ("sigma", "log_relief", "relief_frac", "info")}
_WEAK = sum((STATS[s] for s in ("e8_ref", "e32_ref", "e2_e32", "e128_long", "q32_ref")), ())  # each alone within refit noise
_SMALL = FAMILIES["number of tops"] + FAMILIES["trace against retrace"] + FAMILIES["relief and noise level"]
FAMILIES |= {"5 weak stats together": _WEAK, "weak stats and small groups": _WEAK + _SMALL,
             "weak stats but e32_ref, small groups": tuple(n for n in _WEAK if not n.endswith(":e32_ref")) + _SMALL}
OUT = d.OUT / "ablation.jsonl"
STEP, TREES = 20, 300


def warm(n: int) -> np.ndarray:
    """Weight of p per line."""
    return 1.0 - np.exp(-np.maximum(np.arange(1, n + 1) - te.LAG, 0) / 32.0)


def rows(phase: int) -> tuple[np.ndarray, np.ndarray]:
    parts = [(name, None) for name in d.train.FIT_LISTS]
    parts += [(name, sum(len(lab) for _, _, lab in d.read_chunks(name)) // 2) for name in d.train.CLEAN_LISTS] + [(d.LISTS["train"], None)]
    X, y, k = [], [], 0
    for name, stop in parts:
        for F, vis, labels in d.read_chunks(name, stop):
            xd, yd, _, _ = d.train._rows(F, vis, labels, phase * 7 + k, STEP)
            X.append(xd.astype(np.float32)), y.append(yd)
            k += len(labels)
    return np.concatenate(X), np.concatenate(y)


def score(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    """p per line with the fixed first line, and with the warm-up."""
    F, px = job
    z = te.predict(te.temporal_scan(F, px), d._MODEL["det"])[:, 0]
    return te.accumulate(z, 1).astype(np.float32), np.maximum.accumulate(warm(z.size) / (1.0 + np.exp(-np.clip(z, -30, 30)))).astype(np.float32)


def report(name: str, res: dict, sets: dict, kind: int) -> dict:
    """Level, mean delay cost, missed and failed per group."""
    s = {k: {"p": v[kind], "labels": sets[k][1]} for k, v in res.items()}
    tau = d.common_level(np.concatenate([s[n]["p"][:, -1] for n in d.train.CLEAN_LISTS]), s[d.LISTS["level"]]["p"][:, -1])
    sp = is_sparse(s["mix_choose"]["labels"])
    t = {"tune": d.stats(s["tune"], tau), "tune_sparse": d.stats(s["tune_sparse"], tau), "mixed dense": d.stats(s["mix_choose"], tau, ~sp),
         "mixed sparse": d.stats(s["mix_choose"], tau, sp)}
    out = {"name": name, "tau": round(tau, 4), **{k: [round(v["mean"], 1), v["missed"], v["premature"], round(100 * v["far"], 1)] for k, v in t.items()}}
    out["cost"] = round(float(np.mean([v["mean"] for v in t.values()])), 2)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    print(time.strftime("%H:%M:%S"), json.dumps(out), flush=True)
    return out


def main() -> None:
    done = {json.loads(x)["name"] for x in OUT.read_text().splitlines()} if OUT.exists() else set()
    sets = d.choosing_sets()
    X, y = rows(0)
    print(f"{len(y)} rows", flush=True)
    order = [("ref", (), 0), ("lines", None, 0), ("ref1", (), 1), ("ref2", (), 2), *((k, v, 0) for k, v in FAMILIES.items())]
    now = 0
    for name, hide, phase in order[:1] if "--quick" in sys.argv else order:
        if name in done:
            continue
        if phase != now:
            (X, y), now = rows(phase), phase
        use = [i for i, n in enumerate(te.NAMES) if hide is None or (n not in LINES and n not in hide)]
        Z = np.zeros_like(X)
        Z[:, use] = X[:, use]
        det = d.train.fit_trees(Z, y, None, **{**d.train.DET_PARAMS, "max_iter": TREES})
        del Z
        with ProcessPoolExecutor(5, initializer=d._init, initargs=({"det": det},)) as pool:
            res = {}
            for k, (F, labels) in sets.items():
                got = list(pool.map(score, [(f, float(lab["pixel_size_nm"])) for f, lab in zip(F, labels)], chunksize=16))
                res[k] = [np.stack([g[j] for g in got]) for j in (0, 1)]
        report(name, res, sets, 0)
        if name in ("ref", "ref1", "ref2"):
            report(f"warm {name}", res, sets, 1)


if __name__ == "__main__":
    main()

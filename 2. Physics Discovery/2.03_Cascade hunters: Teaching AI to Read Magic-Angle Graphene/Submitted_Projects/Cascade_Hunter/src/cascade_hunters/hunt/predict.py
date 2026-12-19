"""Predict a split and write a submission CSV (resumable, parallel).

    python -m cascade_hunters.hunt.predict --split test --out submissions/hunter_test.csv --workers 8
    python -m cascade_hunters.hunt.predict --split dev  --out dev.csv --workers 8 && python -m cascade_hunters.score dev.csv

Per-map results (answer, misfit of every fitted cascade, fitted instrument parameters, timing) are cached as JSON in
--cache, so an interrupted run continues where it stopped.
"""
import argparse, csv, json, os, time
from pathlib import Path
from ..io import pseudo_ids, load_pseudo
from .decide import validate_rows, decide, probabilities

_H = None
_OPTS = {}


def _init(opts):
    global _H, _OPTS
    _OPTS = opts
    from .pipeline import Hunter
    _H = Hunter(k=opts["k"], cnn=opts["cnn"], calibration=opts["calibration"], edge_prior=opts["edge_prior"])


def _one(pid):
    cache = Path(_OPTS["cache"]) / f"{pid}.json"
    if cache.exists():
        # the fits are cached; the decision is recomputed with the current calibration and decision rule
        ans = json.loads(cache.read_text())
        mis = ans["misfit"]
        if _OPTS["edge_prior"]:
            mis = {n: m + ans["edge_penalty"].get(n, 0.0) / ans["n_cols"] for n, m in mis.items()}
        ans.update(decide(probabilities(mis, _H.cal["tau"]), _H.index, _H.A))
        return ans
    pe = load_pseudo(pid, _OPTS["split"])
    ans = _H.predict(pe["current"], pe["gate"], pe["didv"])
    ans["id"] = pid; ans["level"] = pe["meta"].get("level")
    cache.write_text(json.dumps(ans, default=float))
    return ans


def run(split, out, workers=1, k=10, cnn=None, calibration=None, edge_prior=False, cache=None, ids=None):
    ids = ids or pseudo_ids(split)
    cache = cache or f".hunt_cache/{split}" + ("_edges" if edge_prior else "")
    Path(cache).mkdir(parents=True, exist_ok=True)
    opts = dict(split=split, k=k, cnn=cnn, calibration=calibration, edge_prior=edge_prior, cache=cache)
    t0 = time.time(); res = []
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init, initargs=(opts,)) as pool:
            for i, a in enumerate(pool.imap_unordered(_one, ids)):
                res.append(a); _progress(i, len(ids), a, t0)
    else:
        _init(opts)
        for i, pid in enumerate(ids):
            a = _one(pid); res.append(a); _progress(i, len(ids), a, t0)
    rows = [dict(id=a["id"], theta=a["theta"], eps=a["eps"], w0w1=a["w0w1"], theta_sigma=round(a["theta_sigma"], 4),
                 eps_sigma=round(a["eps_sigma"], 4), w0w1_sigma=round(a["w0w1_sigma"], 4))
            for a in sorted(res, key=lambda a: a["id"])]
    validate_rows(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows in {time.time() - t0:.0f}s")
    return res


def _progress(i, n, a, t0):
    print(f"[{i + 1}/{n}] {a['id']} -> th {a['theta']:.2f} eps {a['eps']:.0f} w {a['w0w1']:.1f} "
          f"(best misfit {min(a['misfit'].values()):.1e}, {a['seconds']:.0f}s) [{time.time() - t0:.0f}s]", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--k", type=int, default=10, help="shortlist size per proposer before widening")
    ap.add_argument("--cnn", default=None, help="trained CNN proposer (models/cnn.pt), optional")
    ap.add_argument("--calibration", default="models/calibration.json")
    ap.add_argument("--edge_prior", action="store_true", help="use the gate-clipping artefact (ablation only)")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--shard", default=None, help="i/n: only every n-th map from the i-th (0-based), for CI matrices")
    ap.add_argument("--require_cached", action="store_true",
                    help="fail instead of fitting if a map has no cached fit (assembling sharded runs)")
    a = ap.parse_args(argv)
    ids = pseudo_ids(a.split)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        ids = ids[i::n]
    if a.require_cached:
        cache = Path(a.cache or f".hunt_cache/{a.split}" + ("_edges" if a.edge_prior else ""))
        missing = [i for i in ids if not (cache / f"{i}.json").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} maps have no cached fit in {cache}: {missing[:10]}")
    run(a.split, a.out, a.workers, a.k, a.cnn, a.calibration, a.edge_prior, a.cache, ids=ids)


if __name__ == "__main__":
    main()

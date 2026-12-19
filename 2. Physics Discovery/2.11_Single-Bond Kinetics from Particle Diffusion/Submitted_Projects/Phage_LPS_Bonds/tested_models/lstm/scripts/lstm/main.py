"""Phase 0 CLI: torch check, loader smoke test, pydantic skeleton and harness.

Usage from the repo root:
    uv run python -m scripts.lstm.main fase0     # everything in sequence
    uv run python -m scripts.lstm.main fase1     # features + baselines (LOOV)
    uv run python -m scripts.lstm.main fase2     # first LSTM (LOOV, k vs delta)
    uv run python -m scripts.lstm.main torch     # torch/cuda only
    uv run python -m scripts.lstm.main smoke     # loader only (schema + counts)
    uv run python -m scripts.lstm.main config    # pydantic skeleton only
    uv run python -m scripts.lstm.main harness   # score.py with dummy only
"""

import sys

import numpy as np

from . import harness
from .config import ExperimentConfig
from .data import TrackLoader

# Verification movies: the 6 from examples + 1 from data + 1 from test.
SMOKE_MOVIES = [
    ("8PXAOX", "examples_bonds"),
    ("BWPU3Z", "examples_bonds"),
    ("9HV39E", "examples_bonds"),
    ("SAUJ7P", "examples_kinetics"),
    ("FZKVZK", "examples_kinetics"),
    ("X6BIQ3", "examples_kinetics"),
    ("8OCMTT", "data"),
    ("3PUZ2I", "test"),
]


def sep(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def torch_check() -> None:
    import torch

    print("torch", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))


def smoke() -> None:
    loader = TrackLoader()
    total_bonds = 0
    for mid, split in SMOKE_MOVIES:
        missing, nrows, cols = loader.check(mid, split)
        has_bonds = "bonds" in cols
        if has_bonds:
            total_bonds += nrows
        print(
            f"{split:16s} {mid:8s} rows={nrows:7d}  bonds={has_bonds}  "
            f"missing={sorted(missing) or 'none'}"
        )
    print(f"labeled positions (examples_bonds): {total_bonds}")


def config_check() -> None:
    cfg = ExperimentConfig(id="demo", notes="pydantic skeleton")
    print(cfg.model_dump())


BOND_MOVIES = ["8PXAOX", "BWPU3Z", "9HV39E"]  # examples_bonds, all N=6


def _stack(feats_by_movie: dict, train_ids: list[str]):
    import polars as pl

    return pl.concat([feats_by_movie[m] for m in train_ids])


def run_fase1() -> None:
    from .baselines import HeuristicBaseline, LogisticBaseline
    from .evaluate import loov
    from .experiments import log_run
    from .features import FeatureExtractor

    loader = TrackLoader()
    fx = FeatureExtractor()
    feats_by_movie = {
        m: fx.per_position(loader.load(m, split="examples_bonds")) for m in BOND_MOVIES
    }
    for m, f in feats_by_movie.items():
        print(f"{m}: {len(f)} positions, bonds {sorted(f['bonds'].unique().to_list())}")

    sep("Baseline 1: heuristic (median + D(k) mapping), LOOV")
    h = loov(
        BOND_MOVIES,
        feats_by_movie,
        lambda tr: HeuristicBaseline().fit(_stack(feats_by_movie, tr)),
    )
    print(h)
    log_run("fase1_heuristic", h, "LOOV 3 movies, median + D(k) mapping")

    sep("Baseline 2: linear logistic (torch), LOOV")
    l = loov(
        BOND_MOVIES,
        feats_by_movie,
        lambda tr: LogisticBaseline().fit(_stack(feats_by_movie, tr)),
    )
    print(l)
    log_run(
        "fase1_logistic",
        l,
        "LOOV 3 movies, linear logistic on per-position features",
    )


def _delta_to_k(pred_delta: np.ndarray, tids: np.ndarray, n_max: int) -> np.ndarray:
    """Accumulate predicted deltas per track to recover k (clip to 1..n_max)."""
    k = np.empty(len(pred_delta), dtype=np.int64)
    for tid in np.unique(tids):
        idx = np.where(tids == tid)[0]  # already in position order within the track
        k[idx] = np.clip(1 + np.cumsum(pred_delta[idx]), 1, n_max)
    return k


def run_fase2() -> None:
    from .config import ModelConfig, TrainConfig
    from .dataset import cached_features, make_windows
    from .experiments import log_run
    from .train import fit_model, predict

    loader = TrackLoader()
    feats = {m: cached_features(loader, m, "examples_bonds") for m in BOND_MOVIES}
    W = 32
    wins = {
        head: {m: make_windows(feats[m], W, head) for m in BOND_MOVIES}
        for head in ("k", "delta_k")
    }

    tcfg = TrainConfig(epochs=10, lr=1e-3, batch_size=256, seed=0)
    results = []
    for cell in ("lstm", "gru"):
        for head in ("k", "delta_k"):
            mcfg = ModelConfig(
                cell=cell, head=head, hidden=64, window=W, bidirectional=True
            )
            per_fold = []
            for held in BOND_MOVIES:
                train_ids = [m for m in BOND_MOVIES if m != held]
                Xtr = np.concatenate([wins[head][m][0] for m in train_ids])
                ytr = np.concatenate([wins[head][m][1] for m in train_ids])
                n_classes = 6 if head == "k" else 3
                model = fit_model(mcfg, tcfg, Xtr, ytr, n_classes)
                Xv, _, tids, _poss, bonds = wins[head][held]
                pred_cls = predict(model, Xv)
                if head == "k":
                    pred = pred_cls + 1
                else:
                    pred = _delta_to_k(pred_cls - 1, tids, int(bonds.max()))
                d = np.abs(pred - bonds)
                per_fold.append(
                    {"exact": float((d == 0).mean()), "mae": float(d.mean())}
                )
            agg = {
                "exact": float(np.mean([f["exact"] for f in per_fold])),
                "mae": float(np.mean([f["mae"] for f in per_fold])),
            }
            results.append((cell, head, agg))
            print(
                f"{cell:4s} head={head:5s} exact={agg['exact']:.3f} mae={agg['mae']:.3f}"
            )
            log_run(
                f"fase2_{cell}_{head}",
                agg,
                f"LOOV 3 movies, window={W}, hidden=64, bidir",
            )

    best_k = max((r for r in results if r[1] == "k"), key=lambda r: r[2]["exact"])
    best_d = max((r for r in results if r[1] == "delta_k"), key=lambda r: r[2]["exact"])
    print("\nPhase 1 reference (logistic): exact=0.330 mae=0.882")
    print(f"best k head:     {best_k[0]} exact={best_k[2]['exact']:.3f}")
    print(f"best delta head: {best_d[0]} exact={best_d[2]['exact']:.3f}")


def run_harness() -> None:
    loader = TrackLoader()
    sep("score.py bonds (constant k=3 dummy)")
    sub_dir = harness.dummy_bonds(loader, harness.OUT / "dummy_bonds", constant_k=3)
    harness.run_score_bonds(harness.PUBLIC / "examples_bonds" / "tracks", sub_dir)

    sep("score.py params (dummy = truth, merge check)")
    sub_csv = harness.dummy_params(harness.OUT / "dummy_params.csv")
    harness.run_score_params(harness.KINETICS, sub_csv)


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "fase0"
    if cmd == "torch":
        torch_check()
    elif cmd == "smoke":
        smoke()
    elif cmd == "config":
        config_check()
    elif cmd == "harness":
        run_harness()
    elif cmd == "fase1":
        run_fase1()
    elif cmd == "fase2":
        run_fase2()
    elif cmd == "fase0":
        sep("torch / cuda")
        torch_check()
        sep("loader smoke test")
        smoke()
        sep("pydantic skeleton")
        config_check()
        run_harness()
    else:
        print(__doc__)
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv)

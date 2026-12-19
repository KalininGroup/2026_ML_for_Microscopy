"""Export the vol_20 lattice, the frozen learned model and display frames for the workstation.

    python presentation/workstation/export_workstation.py PREPARED_DATA_DIR OUTPUT_DIR

Every setting the simulator can show for vol_20 (the recorded 9x9x9 grid plus its two-step
rendered margin) is rendered with the pinned simulator. A setting is kept only when the SHA-256
of its pixels starts with the hash stored in the packaged feature table. The classical
Tenengrad sharpness is computed from the same pixels. The model is exported tree by tree from
the hash-checked checkpoint, without retraining or rounding. Writes ``grid.json``,
``model.json`` and ``frames/<hash16>.webp``. Requires the replay environment.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sem_fastgym.simulator import SEMSimulator

from last.classical import sharpness
from last.learned import load_model
from last.protocol import ASSETS
from last.setup import verify_installed_source

VOLUME = "vol_20"
MARGIN = 2
SEED = 17


def export_model(output: Path) -> None:
    payload = load_model()
    classifier = payload["model"]
    if any(
        classifier.is_categorical_ if classifier.is_categorical_ is not None else []
    ):
        raise ValueError("Categorical splits are not supported")
    trees = []
    for iteration in classifier._predictors:
        group = []
        for predictor in iteration:
            nodes = predictor.nodes
            if nodes["is_categorical"].any():
                raise ValueError("Categorical node")
            group.append(
                dict(
                    feature=nodes["feature_idx"].tolist(),
                    threshold=nodes["num_threshold"].tolist(),
                    missing_left=nodes["missing_go_to_left"].astype(int).tolist(),
                    left=nodes["left"].tolist(),
                    right=nodes["right"].tolist(),
                    leaf=nodes["is_leaf"].astype(int).tolist(),
                    value=nodes["value"].tolist(),
                )
            )
        trees.append(group)
    model = dict(
        source="LAST model-plain.pkl (SHA-256 checked); HistGradientBoostingClassifier trees",
        classes=[int(c) for c in classifier.classes_],
        channels=[int(c) for c in payload["ch"]],
        mean=payload["mean"].tolist(),
        std=payload["std"].tolist(),
        baseline=classifier._baseline_prediction.ravel().tolist(),
        n_features=int(classifier.n_features_in_),
        trees=trees,
    )
    with (output / "model.json").open("x", encoding="utf-8") as target:
        json.dump(model, target, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_installed_source()
    frames = args.output / "frames"
    frames.mkdir(parents=True)
    export_model(args.output)

    with np.load(ASSETS / "tables" / f"{VOLUME}.npz", allow_pickle=False) as table:
        positions = table["pos"].astype(int).tolist()
        features = table["feats"]
        recorded = table["recorded"].tolist()
        hashes = table["hashes"].tolist()
        half = table["half"].astype(int).tolist()
    sim = SEMSimulator(args.data, volume_id=VOLUME, open_world_margin=MARGIN, seed=SEED)
    sim.reset(volume_id=VOLUME, start=(0, 0, 0), seed=SEED)
    grid = sim._get_grid_images(VOLUME)
    if list(grid.half) != half:
        raise ValueError("Recorded half-extent differs from the feature table")

    settings = []
    for position, row, is_recorded, expected in zip(
        positions, features, recorded, hashes, strict=True
    ):
        absolute = tuple(position)
        if grid.inside(absolute) != is_recorded:
            raise ValueError(f"Recorded flag differs at {absolute}")
        image = sim._render_at(absolute)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if not digest.startswith(expected):
            raise ValueError(f"Frame hash differs from the feature table at {absolute}")
        Image.fromarray(image).save(
            frames / f"{digest[:16]}.webp", quality=80, method=6
        )
        settings.append(
            dict(
                p=list(absolute),
                r=int(is_recorded),
                h=digest[:20],
                f=[float(v) for v in row[:2]],
                t=sharpness(image),
            )
        )
    data = dict(
        source=dict(
            dataset="SEM-FASTGym v1.0, doi:10.5281/zenodo.25042491, CC BY 4.0",
            simulator="SEM-FASTGym 95d5048 (MIT), open-world margin 2, seed 17",
            note=(
                "Settings are lattice steps relative to the expert setting. r=1 marks recorded "
                "frames; r=0 frames are rendered by the SEM-FASTGym simulator in the margin. "
                "f holds feature channels 0-1 (steer_lmin_s2, polar_total) from the packaged "
                "table; t is the classical Tenengrad sharpness of the same pixels. Frames are "
                "WebP display copies; hashes refer to the original 388x388 uint8 pixels."
            ),
        ),
        volume=VOLUME,
        half=half,
        margin=MARGIN,
        frame_size=[int(v) for v in image.shape],
        settings=settings,
    )
    with (args.output / "grid.json").open("x", encoding="utf-8") as target:
        json.dump(data, target, separators=(",", ":"))
    print(f"Exported {len(settings)} settings and the model to {args.output}")


if __name__ == "__main__":
    main()

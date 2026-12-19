"""Local checkpoint, validation, and original-image export workflow for DLBlend."""

import json
import platform
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from filelock import FileLock

from . import data, dlblend
from .adapters import Examples, checked_array, make_input, resolve
from .api import DATASETS, MASKS, Case
from .calibration import Calibrator
from .organizer_io import pack_predictions
from .storage import atomic, checksum, digest, save_json

ROOT = Path(__file__).resolve().parents[1]
SEED = dlblend.SEED


@dataclass(frozen=True)
class Network:
    checkpoint_name: str
    module: str
    steps: int
    batch_size: int
    lr: float


NETWORKS = {
    "lama": Network("lama_s4000", "examples.lama", 4000, 8, 3e-5),
    "unet": Network("resunet_s1000", "examples.resunet", 1000, 8, 3e-4),
    "diffusion": Network("diffusion_s5000", "examples.diffusion", 5000, 16, 1e-4),
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint(root, member, fold):
    return root / NETWORKS[member].checkpoint_name / str(fold) / "model.pt"


def _train_images(cases, fold):
    return sorted({case.image_id for case in data.select(cases, "full", fold, "train")})


def _check_checkpoint(path, train_images, manifest, fold):
    receipt = _read(path.with_name("training.json"))
    actual = checksum(path)
    if (
        receipt["sha256"] != actual
        or receipt["train_images"] != train_images
        or receipt["seed"] != SEED + fold
        or receipt.get("manifest", manifest) != manifest
    ):
        raise ValueError(
            f"{path}: checkpoint hash, training membership, manifest or seed mismatch"
        )
    return actual


def checkpoint_hashes(root, cases, manifest):
    """Verify all fifteen model files against their declared training rotations."""
    verified = {}
    for fold in range(data.FOLDS):
        images = _train_images(cases, fold)
        verified[str(fold)] = {
            name: _check_checkpoint(
                _checkpoint(root, name, fold), images, manifest, fold
            )
            for name in NETWORKS
        }
    return verified


def _parameters(member, device, checkpoint):
    params = {"device": device, "precision": "float32", "checkpoint": str(checkpoint)}
    if member == "diffusion":
        params.update(samples=8, sampling_steps=50)
    return params


def train_member(source, dataset, checkpoints, member, fold, initial, device, workers):
    manifest, cases = data.load(source, dataset)
    network = NETWORKS[member]
    path = _checkpoint(checkpoints, member, fold)
    params = _parameters(member, device, initial)
    params.update(
        steps=network.steps,
        batch_size=network.batch_size,
        lr=network.lr,
        workers=workers,
    )
    seed = SEED + fold
    train_cases = data.select(cases, "full", fold, "train")
    if not train_cases:
        raise ValueError(f"Rotation {fold} has no training cases")
    input_hash = checksum(initial)
    train_images = _train_images(cases, fold)
    previous_receipt = initial.with_name("training.json")
    if initial.name == "model.pt" and previous_receipt.is_file():
        previous = _read(previous_receipt)
        if previous["sha256"] != input_hash or not set(previous["train_images"]) <= set(
            train_images
        ):
            raise ValueError(
                "Initial checkpoint has a hash mismatch or training images outside this rotation"
            )

    parent = path.parent.parent
    parent.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(str(parent / f"{fold}.lock")),
        TemporaryDirectory(dir=parent) as temporary,
    ):
        if path.parent.exists():
            raise FileExistsError(f"Choose a fresh checkpoint directory for {path}")
        start = time.perf_counter()
        directory = Path(temporary) / str(fold)
        directory.mkdir()
        staged = directory / path.name
        trainer = resolve(f"{network.module}:train")
        trainer(Examples(train_cases, params, seed), params, seed, staged)
        if not staged.stat().st_size:
            raise ValueError("Training produced an empty checkpoint")
        save_json(
            directory / "training.json",
            {
                "manifest": manifest,
                "seed": seed,
                "sha256": checksum(staged),
                "initial_sha256": input_hash,
                "train_images": train_images,
                "params": {
                    name: value
                    for name, value in params.items()
                    if name != "checkpoint"
                },
                "seconds": time.perf_counter() - start,
            },
        )
        directory.rename(path.parent)
    return path


def _load_networks(checkpoints, fold, device):
    return [
        resolve(f"{network.module}:build")(
            _parameters(member, device, _checkpoint(checkpoints, member, fold))
        )
        for member, network in NETWORKS.items()
    ]


def _load_strongweight():
    return resolve("examples.strongweight:build")()


def _cache_environment(device):
    versions = {}
    for package in ("numpy", "scipy", "scikit-image", "torch", "torchvision"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    sources = {
        str(path.relative_to(ROOT)): checksum(path)
        for directory in ("trustfill", "examples", "configs")
        for path in sorted((ROOT / directory).iterdir())
        if path.suffix in {".py", ".json"} and path.is_file()
    }
    return {
        "device": device,
        "platform": platform.platform(),
        "versions": versions,
        "sources": sources,
    }


class _MemberCache:
    """Store only float32 means; retry incomplete inference a case at a time."""

    def __init__(self, path, checkpoints, fold, device):
        self.path = path
        self.checkpoints = checkpoints
        self.fold = fold
        self.device = device
        self.predictors = None
        self.misses = 0

    def __call__(self, case):
        x = make_input(case, {}, SEED)
        path = self.path / f"{digest(case.case_id)}.npy"
        try:
            stack = np.load(path, allow_pickle=False)
        except (OSError, ValueError, EOFError, BadZipFile):
            stack = None
        if (
            isinstance(stack, np.ndarray)
            and stack.dtype == np.float32
            and stack.shape == (len(dlblend.MEMBERS), *x.image.shape)
            and np.isfinite(stack).all()
            and np.all(stack[:, ~x.mask] == x.image[~x.mask])
        ):
            return stack
        if self.predictors is None:
            self.predictors = [
                *_load_networks(self.checkpoints, self.fold, self.device),
                _load_strongweight(),
            ]
        stack = np.stack(
            [checked_array(predict(x).mean, x, "mean") for predict in self.predictors]
        )
        with atomic(path) as temporary:
            np.save(temporary, stack, allow_pickle=False)
        self.misses += 1
        if self.misses % 100 == 0:
            print(f"Rotation {self.fold}: inferred {self.misses} new cases", flush=True)
        return stack


def fit(source, dataset, checkpoints, output, device):
    manifest, cases = data.load(source, dataset)
    hashes = checkpoint_hashes(checkpoints, cases, manifest)
    environment = _cache_environment(device)
    identity = digest([manifest, hashes, environment, SEED])
    pooled = Calibrator("distance")
    weights, calibration, all_rows = {}, {}, []
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "fit.lock")):
        for fold in range(data.FOLDS):
            fit_cases = data.select(cases, "full", fold, "calibration")
            held_out = data.select(cases, "full", fold, "validation")
            cached = _MemberCache(
                output / "cache" / identity / str(fold), checkpoints, fold, device
            )
            shares, state, rows = dlblend.fit_fold(fit_cases, held_out, cached, pooled)
            weights[str(fold)], calibration[str(fold)] = shares, state
            all_rows.extend(dict(row, fold=fold) for row in rows)
            print(
                f"Rotation {fold}: {len(fit_cases)} calibration and {len(held_out)} validation cases",
                flush=True,
            )
            del cached
        if sorted(row["case_id"] for row in all_rows) != sorted(
            case.case_id for case in cases
        ):
            raise ValueError("The five validation rotations must cover each case once")
        save_json(
            output / "results.json",
            {"rows": all_rows, "overall": dlblend.overall_metrics(all_rows)},
        )
        save_json(
            output / "fit.json",
            {
                "schema": 1,
                "manifest": manifest,
                "seed": SEED,
                "members": list(dlblend.MEMBERS),
                "checkpoint_sha256": hashes,
                "environment": environment,
                "fold_weights": weights,
                "fold_calibration": calibration,
                "pooled_calibration": pooled.state(),
            },
        )
    return output / "fit.json"


def original_input(image):
    case = Case(
        f"original/{image.dataset}/{image.image_id}",
        image.dataset,
        image.image_id,
        image.group_id,
        0,
        image.original_kind,
        0,
        0,
        image.truth,
        np.zeros_like(image.original_mask),
    )
    # The original seed depends on the image ID and is shared across rotations.
    return make_input(case, {}, SEED)


def _averaged_networks(originals, checkpoints, device):
    averages = [
        np.zeros((len(NETWORKS), *image.truth.shape), dtype=np.float64)
        for image in originals
    ]
    for fold in range(data.FOLDS):
        predictors = _load_networks(checkpoints, fold, device)
        for image, totals in zip(originals, averages, strict=True):
            x = original_input(image)
            for index, predict in enumerate(predictors):
                mean = checked_array(predict(x).mean, x, "mean")
                totals[index] += mean.astype(np.float64) / data.FOLDS
        print(
            f"Original means from rotation {fold}: {len(originals)} images", flush=True
        )
        del predictors, predict
    return averages


def _average_weights(weights):
    if set(weights) != {str(fold) for fold in range(data.FOLDS)} or any(
        set(by_mask) != set(MASKS) for by_mask in weights.values()
    ):
        raise ValueError("Expected weights for all five rotations and six mask kinds")
    result = {}
    for kind in MASKS:
        shares = np.array(
            [weights[str(fold)][kind] for fold in range(data.FOLDS)], dtype=np.float64
        )
        if (
            shares.shape != (data.FOLDS, len(dlblend.MEMBERS))
            or not np.isfinite(shares).all()
            or (shares < 0).any()
            or not np.allclose(shares.sum(axis=1), 1.0, rtol=0, atol=1e-10)
        ):
            raise ValueError(f"Invalid mixture weights for {kind}")
        result[kind] = shares.mean(axis=0)
    return result


def _write_channel(output, channel, originals, predictions):
    fields = {
        f"{image_id}__{name}": array
        for image_id, prediction in predictions.items()
        for name, array in prediction.items()
    }
    inputs = {image.image_id: {"mask": image.original_mask} for image in originals}
    files = {}
    for part, arrays in (
        ("full", fields),
        ("payload", pack_predictions(predictions, inputs)),
    ):
        path = output / f"{channel}-{part}.npz"
        np.savez_compressed(path, **arrays)
        files[path.name] = checksum(path)
    return files


def export(source, dataset, checkpoints, fit_path, output, device, image_id=None):
    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    manifest, cases = data.load(source, dataset)
    original_count = len({case.image_id for case in cases})
    fitted = _read(fit_path)
    if (
        fitted["schema"] != 1
        or fitted["manifest"] != manifest
        or fitted["seed"] != SEED
        or fitted["members"] != list(dlblend.MEMBERS)
        or fitted["checkpoint_sha256"]
        != checkpoint_hashes(checkpoints, cases, manifest)
    ):
        raise ValueError(
            "Fit metadata does not match the dataset, members, seed or checkpoints"
        )
    weights = _average_weights(fitted["fold_weights"])
    state = fitted["pooled_calibration"]
    if (
        state["kind"] != "distance"
        or state["cases"] != len(cases)
        or state["images"] != original_count
    ):
        raise ValueError(
            "Export requires pooled calibration over all five held-out rotations"
        )
    cal = Calibrator.from_state(state)
    originals = [
        image
        for image in data._images(source)
        if image_id is None or image.image_id == image_id
    ]
    if not originals:
        raise ValueError(f"No original image matches {image_id!r}")
    averages = _averaged_networks(originals, checkpoints, device)
    strong = _load_strongweight()
    predictions = {channel: {} for channel in DATASETS}
    records = {}
    for image, network_means in zip(originals, averages, strict=True):
        x = original_input(image)
        classical = np.where(x.mask, strong(x).mean, x.image)
        members = np.concatenate((network_means, classical[None, :, :]), axis=0)
        prediction = dlblend.mean_prediction(members, weights[x.mask_kind])
        mean = checked_array(prediction.mean, x, "mean")
        std = checked_array(cal.predict(x, prediction), x, "std", sigma=True)
        predictions[image.dataset][image.image_id] = {"mean": mean, "std": std}
        records[image.image_id] = {"seed": x.seed, "mask_kind": x.mask_kind}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp) / "export"
        directory.mkdir()
        files = {}
        for channel, values in predictions.items():
            if values:
                images = [image for image in originals if image.dataset == channel]
                files.update(_write_channel(directory, channel, images, values))
        save_json(
            directory / "export.json",
            {
                "manifest": manifest,
                "images": records,
                "calibration_scope": "five held-out rotations",
                "fit_sha256": checksum(fit_path),
                "checkpoint_sha256": fitted["checkpoint_sha256"],
                "device": device,
                "files": files,
            },
        )
        directory.rename(output)
    return output

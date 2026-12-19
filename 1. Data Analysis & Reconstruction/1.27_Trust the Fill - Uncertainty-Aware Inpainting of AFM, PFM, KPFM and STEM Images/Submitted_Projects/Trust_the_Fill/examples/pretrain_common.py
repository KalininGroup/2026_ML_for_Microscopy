"""Shared data, masking and training loop for the deep-learning adapters.

Used by the residual U-Net and later by LaMa and conditional diffusion.
External data serve only for pretraining, Challenge Train only for fine-tuning.
Every statistic and every fill comes from the pixels that remain visible.
"""

import copy
import hashlib
import json
import math
import os
import shutil
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from trustfill.api import MASKS, TrainingExample
from trustfill.masks import proposals
from trustfill.pretraining import WARWICK, load_pretraining

FAMILIES = {
    "spm": ("afm_height", "pfm_amplitude", "topography", "kpfm"),
    "stem": ("stem",),
}
CROP_SIZE = 256
AFM_ZOOM = 2
CUTOFF_REPLICATES = 5
MASK_ATTEMPTS = 20
EXTERNAL_VALIDATION_FRACTION = 0.05
WARMUP_FRACTION = 0.05
FINAL_LEARNING_RATE_FRACTION = 0.1
GRADIENT_CLIP_NORM = 1.0


def family_of(dataset: str) -> str:
    """Map a Challenge channel to its network family.

    Args:
        dataset: Challenge channel name such as "kpfm".

    Returns:
        "spm" for scanning probe channels, "stem" for STEM.
    """
    for family, datasets in FAMILIES.items():
        if dataset in datasets:
            return family
    raise ValueError(f"unknown dataset {dataset}")


@dataclass(frozen=True)
class ImageSource:
    """Images that share one draw weight, e.g. one Challenge channel or one external archive.

    Attributes:
        name: label for logs.
        images: 2D float32 arrays, NaN marks original gaps.
        masks: mask kinds that may be drawn for these images.
        weight: relative draw probability within its family.
        rotate: allow 90 degree rotations (STEM only, scan direction matters for SPM).
    """

    name: str
    images: list[np.ndarray]
    masks: tuple[str, ...]
    weight: float
    rotate: bool


def recover_images(examples: Iterable[TrainingExample]) -> dict[str, list[np.ndarray]]:
    """Rebuild each visible Challenge Train image once from its 30 prepared cases.

    Args:
        examples: training examples from the runner; target is known only on holdout.

    Returns:
        Images per channel, each of shape (height, width), NaN on the original gap M.
    """
    images, seen = {}, set()
    for example in examples:
        image = np.where(example.holdout, example.target, example.x.image).astype(np.float32)
        missing = np.isnan(image)
        key = hashlib.sha256(missing.tobytes() + np.where(missing, 0, image).tobytes()).hexdigest()
        if key not in seen:
            seen.add(key)
            images.setdefault(example.x.dataset, []).append(image)
    return images


def challenge_sources(images: dict[str, list[np.ndarray]], family: str) -> list[ImageSource]:
    """Give every Challenge channel of a family the same draw weight.

    Args:
        images: output of recover_images.
        family: "spm" or "stem".

    Returns:
        One source per channel that has training images.
    """
    return [
        ImageSource(dataset, images[dataset], MASKS, 1.0, family == "stem")
        for dataset in FAMILIES[family]
        if images.get(dataset)
    ]


def external_sources(folder: Path, family: str, validation: bool) -> list[ImageSource]:
    """Load the processed external archives of a family, split by sample group before cropping.

    AFM images are zoomed by AFM_ZOOM and weighted by their zoomed area, so the eleven
    BaSnO3 scans are not overweighted. STEM draws simulated graphene and Warwick equally often,
    Warwick only with its four permitted masks.

    Args:
        folder: directory with mos2.npz, basno3.npz, simulated_graphene.npz and warwick.npz.
        family: "spm" or "stem".
        validation: return the held-out groups instead of the training groups.

    Returns:
        Sources with at least one image.
    """
    names = ("mos2", "basno3") if family == "spm" else ("simulated_graphene", "warwick")
    sources = []
    for name in names:
        archive = load_pretraining(folder / f"{name}.npz")
        indices = [
            index
            for group, members in sorted(archive.groups.items())
            if (int(hashlib.sha256(f"{name}/{group}".encode()).hexdigest()[:8], 16) / 16**8
                < EXTERNAL_VALIDATION_FRACTION) == validation
            for index in members
        ]
        if not indices:
            continue
        images = [archive.images[index, :, :] for index in indices]
        if family == "spm":
            images = [ndimage.zoom(image, AFM_ZOOM, order=3).astype(np.float32) for image in images]
            weight = float(sum(image.size for image in images))
        else:
            weight = 1.0
        masks = WARWICK if name == "warwick" else MASKS
        sources.append(ImageSource(name, images, masks, weight, family == "stem"))
    return sources


def masked_sample(
    source: ImageSource,
    rng: np.random.Generator,
    featurize: Callable[[np.ndarray, np.ndarray, str], np.ndarray],
) -> dict[str, np.ndarray]:
    """Crop, augment and mask one image, then standardize it with its visible pixels.

    Args:
        source: images to draw from.
        rng: random generator of this worker.
        featurize: model inputs from (normalized image with NaN on the mask, mask, mask kind),
            returning shape (channels, height, width).

    Returns:
        "inputs" (channels, size, size), "target" (size, size) in normalized units and zero
        outside the holdout, "holdout" (size, size) bool, "mask" (size, size) bool for M and H.
    """
    for _ in range(MASK_ATTEMPTS):
        image = source.images[int(rng.integers(len(source.images)))]
        original_cutoff = bool(np.isnan(image[-1, :]).all())
        size = min(CROP_SIZE, image.shape[0], image.shape[1])
        top = int(rng.integers(image.shape[0] - size + 1))
        left = int(rng.integers(image.shape[1] - size + 1))
        crop = image[top : top + size, left : left + size]
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
        if not original_cutoff:
            if rng.random() < 0.5:
                crop = crop[::-1, :]
            if source.rotate:
                crop = np.rot90(crop, int(rng.integers(4)), axes=(0, 1))
        crop = np.ascontiguousarray(crop, dtype=np.float64)
        visible = ~np.isnan(crop)
        kind = source.masks[int(rng.integers(len(source.masks)))]
        replicate = int(rng.integers(CUTOFF_REPLICATES)) if kind == "cutoff" else 0
        for proposal, _ in proposals(kind, visible, rng, replicate):
            holdout = proposal & visible
            remaining = visible & ~holdout
            if holdout.any() and remaining.sum() >= 2:
                break
        else:
            continue
        values = crop[remaining]
        normalized = (crop - values.mean()) / (values.std() or 1.0)
        mask = ~remaining
        return {
            "inputs": featurize(np.where(mask, np.nan, normalized), mask, kind),
            "target": np.where(holdout, normalized, 0.0).astype(np.float32),
            "holdout": holdout,
            "mask": mask,
        }
    raise ValueError(f"{source.name}: no usable holdout after {MASK_ATTEMPTS} attempts")


class MaskedImageStream(torch.utils.data.IterableDataset):
    """Endless batches with fresh masks, mixing sources of equal crop size within a batch.

    Each sample draws its source with probability proportional to the source weight, so a batch
    of Challenge channels or of MoS2 and BaSnO3 crops is mixed. Sources with another crop size
    (Warwick 96 px next to simulated graphene 256 px) form their own batches, chosen with
    the summed weight of their sources. Mask kinds are drawn uniformly among the permitted
    ones, cutoff replicates uniformly from 0 to 4.
    """

    def __init__(
        self,
        sources: list[ImageSource],
        featurize: Callable[[np.ndarray, np.ndarray, str], np.ndarray],
        batch_size: int,
        seed: int,
    ) -> None:
        """Store the sampling setup.

        Args:
            sources: image sources of one family.
            featurize: see masked_sample.
            batch_size: samples per batch.
            seed: base seed, combined with the worker index.
        """
        super().__init__()
        if not sources:
            raise ValueError("no image sources")
        self.sources = sources
        self.featurize = featurize
        self.batch_size = batch_size
        self.seed = seed
        self.offset = 0
        self.weights = np.array([source.weight for source in sources], dtype=float)
        sizes = [min(CROP_SIZE, *(min(image.shape) for image in source.images)) for source in sources]
        self.size_groups = [np.flatnonzero(np.array(sizes) == size) for size in sorted(set(sizes))]
        group_weights = np.array([self.weights[members].sum() for members in self.size_groups])
        self.group_probabilities = group_weights / group_weights.sum()

    def batch(self, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        """Draw one batch: a crop size group, then a source per sample within that group.

        Args:
            rng: random generator.

        Returns:
            Stacked masked_sample arrays with a leading batch dimension.
        """
        members = self.size_groups[int(rng.choice(len(self.size_groups), p=self.group_probabilities))]
        chosen = rng.choice(members, size=self.batch_size, p=self.weights[members] / self.weights[members].sum())
        samples = [masked_sample(self.sources[index], rng, self.featurize) for index in chosen]
        return {key: torch.from_numpy(np.stack([sample[key] for sample in samples])) for key in samples[0]}

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        """Yield batches forever, seeded per DataLoader worker and resume offset.

        Returns:
            Iterator over batches.
        """
        worker = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, self.offset, worker.id if worker else 0])
        while True:
            yield self.batch(rng)


def holdout_loss(prediction: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Squared error on the holdout only, averaged per image first, then over the batch.

    Args:
        prediction: normalized prediction, shape (batch, height, width).
        batch: needs "target" and "holdout", shape (batch, height, width).

    Returns:
        Scalar loss.
    """
    holdout = batch["holdout"]
    squared = torch.where(holdout, (prediction.float() - batch["target"]) ** 2, 0.0)
    per_image = squared.sum(dim=(1, 2)) / holdout.sum(dim=(1, 2)).clamp_min(1)
    return per_image.mean()


def state_folder(prefix: str, payload: dict) -> Path:
    """Folder for resumable training snapshots, unique for rotation, images and configuration.

    Args:
        prefix: model abbreviation, e.g. "resunet".
        payload: JSON-serializable identity, e.g. image hashes, config and seed.

    Returns:
        Path below runs/resume.
    """
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    return Path(f"runs/resume/{prefix}-{identity[:16]}")


def file_digest(path: str | Path) -> str:
    """SHA-256 of a file.

    Args:
        path: file path.

    Returns:
        Hex digest.
    """
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_digests(images: dict[str, list[np.ndarray]]) -> list[str]:
    """Order-independent identity of training images.

    Args:
        images: output of recover_images.

    Returns:
        Sorted hex digests.
    """
    return sorted(
        hashlib.sha256(np.nan_to_num(image, nan=np.inf).tobytes()).hexdigest()
        for channel in images.values()
        for image in channel
    )


def learning_rate(step: int, steps: int, peak: float) -> float:
    """Linear warmup, then cosine decay to FINAL_LEARNING_RATE_FRACTION of the peak.

    Args:
        step: current step, starting at 0.
        steps: total steps.
        peak: peak learning rate.

    Returns:
        Learning rate for this step.
    """
    warmup = max(1, round(WARMUP_FRACTION * steps))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (FINAL_LEARNING_RATE_FRACTION + (1 - FINAL_LEARNING_RATE_FRACTION) * 0.5 * (1 + math.cos(math.pi * progress)))


def train_networks(
    networks: dict[str, nn.Module],
    streams: dict[str, MaskedImageStream],
    compute_loss: Callable[[nn.Module, dict[str, torch.Tensor]], torch.Tensor],
    config: dict,
    folder: Path,
    validation: dict[str, list[dict[str, torch.Tensor]]] | None = None,
) -> list[dict]:
    """Train one network per family with AdamW, alternating families every step.

    A non-finite loss stops training immediately with FloatingPointError.

    Snapshots of networks, optimizers, scalers and step are saved to folder every
    config["checkpoint_every"] steps and reloaded after an interruption. The folder is removed
    after the last step; the caller then saves the final weights.

    Args:
        networks: network per family, already on config["device"].
        streams: batch stream per family; families without a stream are left unchanged.
        compute_loss: loss of a network on a batch that is already on the device.
        config: steps, lr, weight_decay, precision ("float32", "float16", "bfloat16"),
            device, workers, log_every, checkpoint_every.
        folder: snapshot folder, see state_folder.
        validation: optional fixed batches per family, evaluated at every log step.

    Returns:
        Log records with step, seconds per step, losses and peak GPU memory.
    """
    device = torch.device(config.get("device", "cpu"))
    steps = int(config["steps"])
    precision = config.get("precision", "float32") if device.type == "cuda" else "float32"
    autocast_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(precision)
    families = [family for family in networks if family in streams]
    optimizers = {
        family: torch.optim.AdamW(networks[family].parameters(), lr=config["lr"], weight_decay=config.get("weight_decay", 0.0001))
        for family in families
    }
    scalers = {family: torch.amp.GradScaler(device.type, enabled=precision == "float16") for family in families}
    snapshot = folder / "state.pt"
    start = 0
    if snapshot.exists():
        state = torch.load(snapshot, map_location=device, weights_only=True)
        for family in families:
            networks[family].load_state_dict(state["networks"][family])
            optimizers[family].load_state_dict(state["optimizers"][family])
            scalers[family].load_state_dict(state["scalers"][family])
        start = int(state["step"])
        print(f"resumed {folder} at step {start}", flush=True)
    workers = int(config.get("workers", 0))
    loaders = {}
    for family in families:
        streams[family].offset = start
        loaders[family] = iter(torch.utils.data.DataLoader(
            streams[family], batch_size=None, num_workers=workers,
            pin_memory=device.type == "cuda", persistent_workers=workers > 0))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log, running, clock, last = [], {family: [] for family in families}, time.perf_counter(), start
    log_every = int(config.get("log_every", 100))
    checkpoint_every = int(config.get("checkpoint_every", 1000))
    for step in range(start, steps):
        for family in families:
            network, optimizer, scaler = networks[family].train(), optimizers[family], scalers[family]
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, steps, config["lr"])
            batch = {key: value.to(device, non_blocking=True) for key, value in next(loaders[family]).items()}
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                loss = compute_loss(network, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{family}: non-finite loss {loss.item()} at step {step + 1} with precision {precision}. "
                    "Training stopped; try precision float32 or a lower learning rate.")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(network.parameters(), GRADIENT_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            running[family].append(loss.item())
        done = step + 1
        if done % log_every == 0 or done == steps:
            record = {
                "step": done,
                "seconds_per_step": (time.perf_counter() - clock) / (done - last),
                **{f"{family}_loss": float(np.mean(values)) for family, values in running.items() if values},
            }
            if validation:
                record.update(evaluate(networks, validation, compute_loss, device, autocast_dtype))
            if device.type == "cuda":
                record["peak_gpu_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            print(json.dumps(record), flush=True)
            log.append(record)
            running, clock, last = {family: [] for family in families}, time.perf_counter(), done
        if done % checkpoint_every == 0 and done < steps:
            folder.mkdir(parents=True, exist_ok=True)
            temporary = folder / "state.tmp"
            torch.save({
                "step": done,
                "networks": {family: networks[family].state_dict() for family in families},
                "optimizers": {family: optimizers[family].state_dict() for family in families},
                "scalers": {family: scalers[family].state_dict() for family in families},
            }, temporary)
            os.replace(temporary, snapshot)
    shutil.rmtree(folder, ignore_errors=True)
    return log


@torch.no_grad()
def evaluate(
    networks: dict[str, nn.Module],
    validation: dict[str, list[dict[str, torch.Tensor]]],
    compute_loss: Callable[[nn.Module, dict[str, torch.Tensor]], torch.Tensor],
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    """Mean loss on fixed validation batches per family, in eval mode.

    Args:
        networks: network per family.
        validation: fixed batches per family.
        compute_loss: see train_networks.
        device: computation device.
        autocast_dtype: mixed precision type or None.

    Returns:
        "<family>_validation_loss" per family.
    """
    result = {}
    for family, batches in validation.items():
        network, losses = networks[family].eval(), []
        for batch in batches:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                losses.append(compute_loss(network, batch).item())
        result[f"{family}_validation_loss"] = float(np.mean(losses))
    return result


@torch.no_grad()
def mode_gap(
    networks: dict[str, nn.Module],
    batches: dict[str, list[dict[str, torch.Tensor]]],
    compute_output: Callable[[nn.Module, dict[str, torch.Tensor]], torch.Tensor],
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    """Compare train and eval mode on identical batches; batch-independent networks agree.

    Args:
        networks: network per family.
        batches: fixed batches per family.
        compute_output: normalized prediction of a network, shape (batch, height, width).
        device: computation device.
        autocast_dtype: mixed precision type or None.

    Returns:
        Per family the holdout loss in both modes and the largest relative output difference
        |train - eval| / |eval| over the batches.
    """
    result = {}
    for family, family_batches in batches.items():
        training, evaluation, gaps = [], [], []
        for batch in family_batches:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                output_eval = compute_output(networks[family].eval(), batch).float()
                output_train = compute_output(copy.deepcopy(networks[family]).train(), batch).float()
            evaluation.append(holdout_loss(output_eval, batch).item())
            training.append(holdout_loss(output_train, batch).item())
            gaps.append(((output_train - output_eval).norm() / output_eval.norm().clamp_min(1e-12)).item())
        result[f"{family}_train_mode_loss"] = float(np.mean(training))
        result[f"{family}_eval_mode_loss"] = float(np.mean(evaluation))
        result[f"{family}_relative_mode_gap"] = float(np.max(gaps))
    return result

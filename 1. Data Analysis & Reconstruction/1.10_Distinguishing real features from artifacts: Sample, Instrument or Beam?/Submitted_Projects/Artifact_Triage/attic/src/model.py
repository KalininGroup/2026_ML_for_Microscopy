"""Trainable segmentation model, with imbalance handled from measurement.

The model is a U-Net with a pretrained encoder (``segmentation-models-pytorch``).
The loss is not hardcoded: ``balance.recommend`` looks at the actual foreground
fraction of the masks you pass in and chooses between

  * balanced          -> BCE + Dice
  * moderately skewed -> BCE (positive-class weighted) + Dice
  * severely skewed   -> Focal + Dice

That way the same file works for a 50/50 mask set and for 0.5% foreground.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src import balance, segment


# --------------------------------------------------------------------- device
def resolve_device(name="auto"):
    """Map ``auto`` / ``cpu`` / ``mps`` / ``cuda`` to a concrete device string."""
    if name is None or name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return str(name)


# ---------------------------------------------------------------------- model
def build_model(
    encoder="resnet18",
    encoder_weights="imagenet",
    in_channels=1,
    classes=1,
):
    """A U-Net with a pretrained encoder.

    ``encoder_weights=None`` skips the download (used by the smoke test and
    for offline runs).
    """
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )


# ---------------------------------------------------------------------- losses
def dice_loss(logits, target, eps=1.0):
    """Soft Dice on probabilities; expects logits and a float target."""
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (prob * target).sum(dims)
    union = prob.sum(dims) + target.sum(dims)
    return 1.0 - ((2.0 * intersection + eps) / (union + eps)).mean()


def focal_loss(logits, target, gamma=2.0, alpha=0.5):
    """Focal loss: down-weights easy background pixels."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = torch.where(target > 0.5, prob, 1.0 - prob)
    alpha_t = torch.where(target > 0.5, alpha, 1.0 - alpha)
    return (alpha_t * (1.0 - p_t).pow(gamma) * bce).mean()


def make_loss(policy, pos_weight=None):
    """Build the loss named by the balance policy."""
    if policy.get("loss") == "focal":
        def criterion(logits, target):
            return focal_loss(logits, target) + dice_loss(logits, target)
        return criterion

    def criterion(logits, target):
        # Build pos_weight on the logits' device: a CPU tensor would break
        # training on MPS/CUDA.
        weight = None
        if pos_weight:
            weight = torch.as_tensor(
                pos_weight, dtype=logits.dtype, device=logits.device
            )
        bce = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=weight
        )
        return bce + dice_loss(logits, target)

    return criterion


# -------------------------------------------------------------------- dataset
class SegmentationDataset(Dataset):
    """In-memory (N, H, W) or (N, H, W, C) images plus binary masks."""

    def __init__(self, images, masks, augment=False, mean=None, std=None, seed=0):
        images = np.asarray(images, dtype=np.float32)
        masks = np.asarray(masks)
        if images.ndim == 3:
            images = images[..., None]

        self.images = images
        self.masks = (masks > 0).astype(np.float32)
        self.augment = augment
        self.mean = float(images.mean()) if mean is None else float(mean)
        self.std = float(images.std()) if std is None else float(std)
        self.std = self.std if self.std > 1e-6 else 1.0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        mask = self.masks[index]

        if self.augment:
            if self.rng.random() < 0.5:
                image = image[:, ::-1]
                mask = mask[:, ::-1]
            if self.rng.random() < 0.5:
                image = image[::-1]
                mask = mask[::-1]
            turns = int(self.rng.integers(0, 4))
            if turns:
                image = np.rot90(image, turns)
                mask = np.rot90(mask, turns)

        image = (image - self.mean) / self.std
        image = np.ascontiguousarray(image, dtype=np.float32)
        mask = np.ascontiguousarray(mask, dtype=np.float32)

        x = torch.from_numpy(image).permute(2, 0, 1)
        y = torch.from_numpy(mask)[None]
        return x, y


# ------------------------------------------------------------------- training
def _val_dice(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            prob = torch.sigmoid(model(xb))
            pred = (prob > 0.5).float()
            intersection = (pred * yb).sum((1, 2, 3))
            union = pred.sum((1, 2, 3)) + yb.sum((1, 2, 3))
            dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
            total += float(dice.sum())
            count += int(dice.numel())
    return total / count if count else 0.0


def fit(
    images,
    masks,
    epochs=30,
    batch_size=4,
    lr=1e-3,
    val_fraction=0.2,
    encoder="resnet18",
    encoder_weights="imagenet",
    device="auto",
    seed=0,
    patience=6,
    augment=True,
    output_dir=None,
    num_workers=0,
    verbose=True,
):
    """Train a U-Net and return the best model plus the measured policy.

    Returns a dict with ``model``, ``history``, ``policy``, ``foreground``,
    ``threshold``, ``train_idx``, ``val_idx`` and ``device``.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(device)

    images = np.asarray(images, dtype=np.float32)
    masks = np.asarray(masks)
    if images.ndim == 3:
        images = images[..., None]
    if len(images) != len(masks):
        raise ValueError("images and masks must have the same length")
    if len(images) < 2:
        raise ValueError("need at least two images to train")

    # ---- measure the imbalance, do not assume it -------------------------
    foreground = float((masks > 0).mean())
    counts = np.array([int((masks <= 0).sum()), int((masks > 0).sum())])
    policy = balance.recommend(counts)

    pos_weight = None
    if policy["strategy"] != "none":
        # (1 - fg) / fg explodes for tiny objects; clip it.
        pos_weight = float(
            np.clip(balance.pos_weights_from_fraction(foreground), 1.0, 20.0)
        )

    loss_fn = make_loss(policy, pos_weight=pos_weight)

    # ---- stratified split by object density ------------------------------
    per_image_fg = np.asarray(masks > 0, dtype=np.float32).mean(axis=(1, 2))
    strata = np.digitize(per_image_fg, [0.01, 0.05, 0.20])
    if len(images) >= 4:
        train_idx, val_idx = balance.stratified_split(strata, val_fraction, seed)
        if len(val_idx) == 0:
            train_idx, val_idx = np.arange(1, len(images)), np.array([0])
        if len(train_idx) == 0:
            train_idx, val_idx = np.asarray(val_idx), np.asarray(val_idx)
    else:
        train_idx = np.arange(len(images))
        val_idx = train_idx

    train_ds = SegmentationDataset(
        images[train_idx], masks[train_idx], augment=augment, seed=seed
    )
    val_ds = SegmentationDataset(
        images[val_idx], masks[val_idx], augment=False,
        mean=train_ds.mean, std=train_ds.std,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    in_channels = images.shape[-1]
    model = build_model(
        encoder=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    best_dice = -1.0
    best_state = None
    since_best = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * len(xb)

        scheduler.step()
        train_loss = running / max(len(train_ds), 1)
        val_dice = _val_dice(model, val_loader, device)
        history.append({"epoch": epoch, "loss": train_loss, "val_dice": val_dice})

        if verbose:
            print(
                f"epoch {epoch:3d}  loss {train_loss:.4f}  "
                f"val_dice {val_dice:.4f}"
            )

        if val_dice > best_dice:
            best_dice = val_dice
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            since_best = 0
        else:
            since_best += 1
            if since_best >= patience:
                if verbose:
                    print(f"early stop at epoch {epoch} (no gain for {patience})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- pick a decision threshold on validation pixels only -------------
    threshold = 0.5
    if len(val_idx):
        probs, targets = [], []
        model.eval()
        with torch.no_grad():
            for xb, yb in val_loader:
                probs.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
                targets.append(yb.numpy())
        probs = np.concatenate(probs).ravel()
        targets = np.concatenate(targets).ravel()
        if probs.size > 200_000:
            pick = np.random.default_rng(seed).choice(
                probs.size, 200_000, replace=False
            )
            probs, targets = probs[pick], targets[pick]
        threshold, _ = balance.find_threshold(probs, targets)

    elapsed = time.perf_counter() - started
    meta = {
        "encoder": encoder,
        "in_channels": int(in_channels),
        "mean": float(train_ds.mean),
        "std": float(train_ds.std),
        "threshold": float(threshold),
        "foreground": foreground,
        "policy": policy,
        "seconds": round(elapsed, 1),
    }

    if output_dir is not None:
        save_checkpoint(Path(output_dir) / "checkpoint.pt", model, meta)

    return {
        "model": model,
        "history": history,
        "policy": policy,
        "foreground": foreground,
        "pos_weight": pos_weight,
        "threshold": float(threshold),
        "train_idx": np.asarray(train_idx),
        "val_idx": np.asarray(val_idx),
        "device": device,
        "meta": meta,
    }


# ------------------------------------------------------------------ inference
def _starts(size, tile, stride):
    if size <= tile:
        return [0]
    positions = list(range(0, size - tile + 1, stride))
    if positions[-1] != size - tile:
        positions.append(size - tile)
    return positions


@torch.no_grad()
def predict_probabilities(
    model,
    image,
    tile_size=512,
    overlap=64,
    batch_size=4,
    device="auto",
    mean=None,
    std=None,
):
    """Slide a model over a large image and return a probability map.

    Overlapping tiles are averaged, so there are no visible seams.
    """
    device = resolve_device(device)
    model.eval().to(device)

    x = np.asarray(image, dtype=np.float32)
    if x.ndim == 2:
        x = x[..., None]

    height, width, _ = x.shape
    # First parameter is the stem conv weight: (out, in, k, k).
    in_channels = next(model.parameters()).shape[1]
    if x.shape[-1] != in_channels:
        x = np.repeat(x[..., :1], in_channels, axis=-1)

    if mean is not None or std is not None:
        x = (x - float(mean if mean is not None else 0.0)) / float(std or 1.0)

    tile = max(64, int(tile_size))
    stride = max(1, tile - int(overlap))

    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h or pad_w:
        x = np.pad(x, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

    padded_h, padded_w = x.shape[:2]
    prob = np.zeros((padded_h, padded_w), dtype=np.float32)
    weight = np.zeros((padded_h, padded_w), dtype=np.float32)

    positions = [
        (y, x0)
        for y in _starts(padded_h, tile, stride)
        for x0 in _starts(padded_w, tile, stride)
    ]

    for start in range(0, len(positions), batch_size):
        chunk = positions[start:start + batch_size]
        batch = np.stack(
            [x[y:y + tile, x0:x0 + tile] for y, x0 in chunk]
        ).transpose(0, 3, 1, 2)
        logits = model(torch.from_numpy(np.ascontiguousarray(batch)).to(device))
        probs = torch.sigmoid(logits).cpu().numpy()[:, 0]

        for (y, x0), p in zip(chunk, probs):
            prob[y:y + tile, x0:x0 + tile] += p
            weight[y:y + tile, x0:x0 + tile] += 1.0

    prob /= np.maximum(weight, 1.0)
    return prob[:height, :width]


def predict_labels(model, image, threshold=0.5, min_area=0, **kwargs):
    """Probability map -> integer label image."""
    prob = predict_probabilities(model, image, **kwargs)
    mask = (prob >= float(threshold)).astype(np.uint8)
    return segment.label_objects(mask, min_area=min_area)


# ----------------------------------------------------------------- checkpoint
def save_checkpoint(path, model, meta=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)
    return path


def load_checkpoint(path, encoder="resnet18", in_channels=1, device="auto"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    meta = checkpoint.get("meta", {})
    model = build_model(
        encoder=encoder,
        encoder_weights=None,
        in_channels=in_channels,
    ).to(resolve_device(device))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, meta


# ---------------------------------------------------------------- smoke test
if __name__ == "__main__":
    from skimage.draw import disk

    rng = np.random.default_rng(0)
    images, masks = [], []
    size = 160
    for _ in range(8):
        image = np.clip(
            rng.normal(0.10, 0.02, (size, size)), 0.0, 1.0
        ).astype(np.float32)
        mask = np.zeros((size, size), dtype=np.uint8)
        for _ in range(int(rng.integers(3, 7))):
            cy, cx = rng.integers(20, size - 20, size=2)
            radius = int(rng.integers(8, 16))
            rr, cc = disk((cy, cx), radius, shape=image.shape)
            image[rr, cc] = rng.uniform(0.6, 0.95)
            mask[rr, cc] = 1
        image = np.clip(image + rng.normal(0.0, 0.02, image.shape), 0.0, 1.0)
        images.append(image)
        masks.append(mask)

    images = np.stack(images)
    masks = np.stack(masks)

    result = fit(
        images,
        masks,
        epochs=6,
        batch_size=2,
        encoder="resnet18",
        encoder_weights=None,
        device="cpu",
        output_dir="outputs/model",
    )
    print("policy:", result["policy"])
    print("threshold:", round(result["threshold"], 3))

    prob = predict_probabilities(
        result["model"],
        images[0],
        tile_size=96,
        overlap=16,
        device="cpu",
        mean=result["meta"]["mean"],
        std=result["meta"]["std"],
    )
    labels = predict_labels(
        result["model"],
        images[0],
        threshold=result["threshold"],
        min_area=20,
        tile_size=96,
        overlap=16,
        device="cpu",
        mean=result["meta"]["mean"],
        std=result["meta"]["std"],
    )
    print("prob:", prob.shape, float(prob.min()), float(prob.max()))
    print("objects:", int(labels.max()))
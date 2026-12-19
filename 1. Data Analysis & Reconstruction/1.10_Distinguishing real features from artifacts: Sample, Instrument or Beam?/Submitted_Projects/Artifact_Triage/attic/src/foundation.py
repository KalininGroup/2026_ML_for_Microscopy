"""Zero-shot instance segmentation with a pretrained foundation model.

Cellpose 4 (Cellpose-SAM) is a generalist segmentation network trained on a
large corpus of microscopy images. It needs **no task-specific labels**, which
makes it the right AI component for a three-day event: you get a learned model
on day one, and you can still fine-tune a U-Net later if the challenge ships
masks.

Cellpose is an optional dependency. Importing this module is cheap; the model
is only loaded (and downloaded, ~1 GB) on the first call to
``segment_cellpose`` and is then cached in memory.
"""
from __future__ import annotations

import numpy as np

_MODELS = {}


def available():
    """True if ``cellpose`` can be imported."""
    try:
        import cellpose  # noqa: F401
        return True
    except Exception:
        return False


def resolve_device(name="auto"):
    """Map ``auto`` / ``cpu`` / ``mps`` / ``cuda`` to a concrete device."""
    import torch

    if name is None or name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return str(name)


def get_model(pretrained="cpsam_v2", device="auto"):
    """Load and cache a Cellpose model for this process."""
    key = (pretrained, device)
    if key in _MODELS:
        return _MODELS[key]

    try:
        from cellpose import models
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "Cellpose is not installed. Run: uv pip install cellpose"
        ) from exc

    import torch

    resolved = resolve_device(device)
    model = models.CellposeModel(
        pretrained_model=pretrained,
        device=torch.device(resolved),
        # bfloat16 is a CUDA optimisation; CPU/MPS are happier in float32.
        use_bfloat16=(resolved == "cuda"),
    )
    _MODELS[key] = model
    return model


def segment_cellpose(
    img,
    diameter=None,
    min_size=15,
    flow_threshold=0.4,
    cellprob_threshold=0.0,
    pretrained="cpsam_v2",
    device="auto",
):
    """Return an integer label image (0 = background).

    Parameters
    ----------
    img : (H, W) or (H, W, 3) float array in [0, 1], or uint8.
    diameter : object diameter in pixels. ``None`` keeps the native scale;
        set it when objects are much smaller/larger than the training range.
    min_size : discard masks smaller than this many pixels.
    flow_threshold : lower keeps more masks (more false positives).
    cellprob_threshold : lower keeps more pixels (larger masks).
    """
    x = np.asarray(img)

    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    else:
        x = x.astype(np.float32)

    if x.ndim == 3 and x.shape[-1] > 3:
        x = x[..., :3]

    model = get_model(pretrained=pretrained, device=device)
    masks, _flows, _styles = model.eval(
        x,
        diameter=diameter,
        channels=None,
        min_size=int(min_size),
        flow_threshold=float(flow_threshold),
        cellprob_threshold=float(cellprob_threshold),
        normalize=True,
        augment=False,
    )

    labels = np.asarray(masks)
    if labels.ndim == 3:  # defensive: single image -> (1, H, W)
        labels = labels[0]
    return labels.astype(np.int32)


if __name__ == "__main__":
    from skimage.draw import disk

    rng = np.random.default_rng(0)
    image = np.clip(rng.normal(0.12, 0.03, (256, 256)), 0.0, 1.0).astype(np.float32)
    for cy, cx, radius in [(70, 80, 13), (150, 170, 11), (200, 60, 9)]:
        rr, cc = disk((cy, cx), radius, shape=image.shape)
        image[rr, cc] = 0.85
    image = np.clip(image + rng.normal(0.0, 0.02, image.shape), 0.0, 1.0)

    print("cellpose available:", available())
    print("device:", resolve_device("auto"))
    labels = segment_cellpose(image, diameter=26, min_size=20)
    print("objects:", int(labels.max()))
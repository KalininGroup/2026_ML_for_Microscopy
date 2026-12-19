"""The settings menu (super plan, section 3.4) and the keep-or-revert rule (D4).

One run = one config dict. B0_CONFIG is the shared starting point. The menu is
the only thing B1 and the agents may change; everything else is fixed below.
"""

import math

SEARCH_SPACE = {
    "arch": ["unet", "unetplusplus", "fpn"],
    "encoder": ["resnet18", "resnet34", "efficientnet-b0"],
    "loss": ["ce", "ce+dice", "focal+dice"],
    "martensite_weight": [1, 2, 4],
    "augment": ["none", "flips", "flips+brightness", "flips+brightness+scale"],
    "crop": [256, 512],
    "lr": [1e-4, 3e-4, 1e-3],
    "postprocess": ["none", "closing"],
}

B0_CONFIG = {
    "arch": "unet",
    "encoder": "resnet34",
    "loss": "ce+dice",
    "martensite_weight": 1,
    "augment": "flips",
    "crop": 512,
    "lr": 3e-4,
    "postprocess": "none",
}

# Fixed for every track (plan section 3.4). Not part of the config on purpose:
# nobody may change them.
FIXED = {
    "encoder_weights": "imagenet",
    "optimizer": "adamw",
    "weight_decay": 1e-4,
    "batch_size": 8,
    "budget_s": 480,  # 8 minutes of training, then prediction on val
    "lr_schedule": "cosine over the time budget",
    "amp": "on CUDA",
}

# D4: keep a change only if val martensite IoU rises by at least this much ...
KEEP_MIN_IOU_GAIN = 0.005
# ... and the martensite-fraction MAE gets worse by at most this many percentage points.
KEEP_MAX_FRAC_MAE_WORSE_PP = 0.5


def _same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return math.isclose(float(a), float(b), rel_tol=1e-9)


def validate_config(cfg):
    """Return a full config: missing keys come from B0_CONFIG.

    Raises ValueError on an unknown setting or a value that is not in the menu.
    Values are normalised to the menu's own objects, so 0.001 and 1e-3 are equal.
    """
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a dict, got {type(cfg).__name__}")
    unknown = sorted(set(cfg) - set(SEARCH_SPACE))
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(unknown)}. Allowed: {', '.join(SEARCH_SPACE)}")
    out = dict(B0_CONFIG)
    for key, value in cfg.items():
        for option in SEARCH_SPACE[key]:
            try:
                if _same(value, option):
                    out[key] = option
                    break
            except (TypeError, ValueError):
                continue
        else:
            raise ValueError(f"{key}={value!r} is not in the menu. Options: {SEARCH_SPACE[key]}")
    return out


def parse_setting(text):
    """Parse a CLI 'key=value' into (key, menu value). Raises ValueError."""
    if "=" not in text:
        raise ValueError(f"expected key=value, got {text!r}")
    key, raw = (s.strip() for s in text.split("=", 1))
    if key not in SEARCH_SPACE:
        raise ValueError(f"unknown setting {key!r}. Allowed: {', '.join(SEARCH_SPACE)}")
    for option in SEARCH_SPACE[key]:
        if str(option) == raw:
            return key, option
        if not isinstance(option, str):
            try:
                if math.isclose(float(raw), float(option), rel_tol=1e-9):
                    return key, option
            except ValueError:
                pass
    raise ValueError(f"{key}={raw!r} is not in the menu. Options: {SEARCH_SPACE[key]}")


def keep_change(new_val, best_val):
    """Rule D4. Both arguments are score dicts with iou_martensite and frac_mae_pp.

    Returns (keep: bool, reason: str). With no best yet, the first ok run is kept.
    """
    if best_val is None:
        return True, "first successful run of the track"
    gain = new_val["iou_martensite"] - best_val["iou_martensite"]
    worse = new_val["frac_mae_pp"] - best_val["frac_mae_pp"]
    if gain < KEEP_MIN_IOU_GAIN:
        return False, f"martensite IoU gain {gain:+.4f} < {KEEP_MIN_IOU_GAIN}"
    if worse > KEEP_MAX_FRAC_MAE_WORSE_PP:
        return False, f"fraction MAE worse by {worse:.2f} pp > {KEEP_MAX_FRAC_MAE_WORSE_PP}"
    return True, f"martensite IoU {gain:+.4f}, fraction MAE {worse:+.2f} pp"

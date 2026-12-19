"""Imaging conditions shared by data generation and by the agent. One dict per mode, controls in SI units."""
N = 1024  # camera pixels per side
MODES = {
    "survey": {"mag": 5e3, "obj.focus": -2e-4, "c2": 22.3, "exposure": 1.0},  # 4 nm/px, 4.1 um field
    # 0.256 nm/px, 263 nm field. Just above 0.25 nm/px, where the simulator starts to place single atoms (50x slower).
    "zoom": {"mag": 7.8e4, "obj.focus": -1e-6, "c2": 21.2, "exposure": 1.0},
}


def normalise(img):
    """Zero median, unit robust noise: the networks see contrast, not dose."""
    import numpy as np
    img = np.asarray(img, np.float32)
    m = np.median(img)
    s = 1.4826 * np.median(np.abs(img - m)) + 1e-6
    return np.clip((img - m) / s, -20, 20)

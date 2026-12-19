"""Reconstruction parameters the web app may set. The client builds its form from GET /api/params/{kind}.

The S2 names are the keys of reconstruction.s2.PARAMS (Petar's method) and are passed to reconstruct() as they are.
The defaults are his tuned values; tests/test_api.py checks they stay equal to reconstruction.s2.PARAMS."""
from __future__ import annotations

PARAMS = {
    "s2": {
        "window_px": {"type": "int", "default": 21, "min": 3, "max": 101, "label": "Focus window (px)"},
        "dog_sigma_px": dict(type="float", default=1.0, min=0.1, max=10, label="Gaussian sigma (px)"),
        "ds": dict(type="int", default=4, min=2, max=16, label="Downsampling factor"),
        "median": dict(type="int", default=1, min=1, max=51, label="Median filter (px)"),
        "subframe": dict(type="bool", default=True, label="Sub-frame focus fit"),
        "smooth": {"type": "bool", "default": True, "label": "Edge-aware smoothing of the height map"},
        "lam": {"type": "float", "default": 30, "min": 0, "max": 1000, "label": "Smoothing strength"},
        "sigma_i": {"type": "float", "default": 50, "min": 1, "max": 255, "label": "Image edges that stop smoothing (grey levels)"},
    },
    "s3": {
        "lod_faces": {"type": "int", "default": 150_000, "min": 10_000, "max": 2_000_000,
                      "label": "Faces in the preview model"},
    },
}
DETECTORS = ("il", "se", "both")


def validate_params(kind: str, raw: dict) -> dict:
    """Return the parameters with defaults filled in. Raise ValueError with a plain message for a bad one."""
    spec = PARAMS[kind]
    unknown = sorted(set(raw) - set(spec))
    if unknown:
        raise ValueError(f"unknown parameter(s) for {kind}: {', '.join(unknown)}")
    out = {}
    for name, s in spec.items():
        v = raw.get(name, s["default"])
        if s["type"] == "bool":
            if not isinstance(v, bool):
                raise ValueError(f"{name} must be true or false")
        else:
            if s["type"] == "float" and type(v) not in (int, float):
                raise ValueError(f"{name} must be numeric")
            if s["type"] == "int" and type(v) is not int:
                raise ValueError(f"{name} must be a whole number")
            if not s["min"] <= v <= s["max"]:
                raise ValueError(f"{name} must be between {s['min']} and {s['max']}")
        out[name] = v
    return out

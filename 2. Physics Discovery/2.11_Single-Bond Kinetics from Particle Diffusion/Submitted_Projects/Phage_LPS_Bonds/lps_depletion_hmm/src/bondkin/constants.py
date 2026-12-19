"""Global constants with provenance, read from ``config/constants.toml``.

Each table of the file carries its values plus ``status`` (provisional, design, placeholder,
fitted) and ``source`` (probe, script or document that produced it). Code reads the values only
through :func:`load_constants`, so that a fitting script can replace them in one place
(:func:`write_constants`; WP2's scripts/fit_emission.py rewrites the ladder, scale, rate-spread
and first-step tables and keeps the others).
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

from . import REPO_ROOT

CONSTANTS_FILE = REPO_ROOT / "config" / "constants.toml"

HEADER = """# Global constants of the bond-count model, with provenance. Loaded by bondkin.constants.
#
# Each table says how its values were obtained (status, source). Tables with status "fitted"
# are written by scripts (see their source); edit the scripts, not this file, for those.
# Units: D in um^2/s, rates in 1/s, times in s, frames are counts; tau = sd of a multiplier
# with mean 1.
"""


def load_constants(path: Path | None = None) -> dict:
    """The constants file as a nested dict (tables -> keys -> values)."""
    with open(path if path is not None else CONSTANTS_FILE, "rb") as fh:
        return tomllib.load(fh)


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("TOML cannot hold NaN/inf here")
        return repr(round(v, 6)) if abs(v) >= 1e-3 or v == 0 else f"{v:.6g}"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def _dump_table(name: str, table: dict, out: list[str]) -> None:
    scalars = {k: v for k, v in table.items() if not isinstance(v, dict)}
    subs = {k: v for k, v in table.items() if isinstance(v, dict)}
    out.append(f"[{name}]")
    out += [f"{k} = {_value(v)}" for k, v in scalars.items()]
    out.append("")
    for k, v in subs.items():
        _dump_table(f"{name}.{k}", v, out)


def write_constants(constants: dict, path: Path | None = None) -> Path:
    """Write the constants dict (tables of scalars, lists and sub-tables) as TOML."""
    out = [HEADER]
    for name, table in constants.items():
        _dump_table(name, table, out)
    path = Path(path) if path is not None else CONSTANTS_FILE
    path.write_text("\n".join(out).rstrip() + "\n")
    load_constants(path)  # round-trip check
    return path

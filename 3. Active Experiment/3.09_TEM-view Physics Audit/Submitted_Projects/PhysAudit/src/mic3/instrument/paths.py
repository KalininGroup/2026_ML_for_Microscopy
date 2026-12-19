"""Locate the TEM-view checkout, the hackathon kit and the abTEM bridge on labcl, worktrees and Colab.

Resolution order (first hit wins):
  1. environment variables ``TEMVIEW_ROOT`` / ``TEMVIEW_KIT`` (kit dir containing ``temview_kit/``);
  2. ``<repo>/data/vendor/...`` and ``<cwd>/data/vendor/...`` (the repo's vendor symlink);
  3. Colab-style siblings: ``./TEM-view``, ``./kit``, ``/content/TEM-view``, ``/content/kit``.

Nothing here reads TEM-view's simulator sources: only directory existence is checked.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _candidates(env: str, rels: list[str]) -> list[Path]:
    out: list[Path] = []
    if os.environ.get(env):
        out.append(Path(os.environ[env]).expanduser())
    for base in (REPO_ROOT, Path.cwd()):
        out += [base / r for r in rels]
    out += [Path("/content") / Path(r).name for r in rels]
    return out


@dataclass(frozen=True)
class VendorPaths:
    temview_root: Path
    kit_dir: Path
    abtem_bridge: Path | None

    def activate(self) -> "VendorPaths":
        """Export TEMVIEW_ROOT and put the kit (and bridge, if not installed) on sys.path."""
        os.environ["TEMVIEW_ROOT"] = str(self.temview_root)
        for p in (self.kit_dir, self.abtem_bridge):
            if p is not None and str(p) not in sys.path:
                sys.path.insert(0, str(p))
        return self


def resolve_vendor_paths() -> VendorPaths:
    root = next(
        (p.resolve() for p in _candidates("TEMVIEW_ROOT", ["data/vendor/TEM-view", "TEM-view", "../TEM-view"])
         if (p / "js").is_dir()),
        None,
    )
    if root is None:
        raise RuntimeError("TEM-view checkout not found: set TEMVIEW_ROOT or link ./data/vendor/TEM-view")
    kit = next(
        (p.resolve() for p in _candidates("TEMVIEW_KIT", ["data/vendor/TEM-view-hackathon-2026/kit", "kit"])
         if (p / "temview_kit" / "__init__.py").is_file()),
        None,
    )
    if kit is None:
        raise RuntimeError("temview_kit not found: set TEMVIEW_KIT or link ./data/vendor/TEM-view-hackathon-2026")
    bridge = root / "tools" / "abtem-bridge"
    return VendorPaths(root, kit, bridge if (bridge / "temview_abtem").is_dir() else None)

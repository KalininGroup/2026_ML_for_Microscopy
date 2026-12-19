import os
import sys
from pathlib import Path


def configure_runtime_env() -> None:
    """Set up Conda DLL lookup and headless Matplotlib before scientific imports."""
    env_root = Path(sys.executable).parent
    conda_bins = [
        env_root,
        env_root / "Scripts",
        env_root / "Library" / "bin",
        env_root / "Library" / "usr" / "bin",
    ]
    conda_entries = [str(path) for path in conda_bins if path.exists()]
    conda_normalized = {
        os.path.normcase(os.path.normpath(entry)) for entry in conda_entries
    }
    remaining_entries = [
        entry for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry and os.path.normcase(os.path.normpath(entry)) not in conda_normalized
    ]
    os.environ["PATH"] = os.pathsep.join(conda_entries + remaining_entries)
    os.environ["MPLBACKEND"] = "Agg"

"""twinlitho-inverse: margin-loss inverse dose design for the TwinLitho benchmark."""
import sys
from pathlib import Path

# The upstream simulator is vendored unchanged so scores match the host benchmark.
_vendor = Path(__file__).resolve().parent.parent / 'third_party' / 'twinlitho'
if str(_vendor) not in sys.path:
    sys.path.insert(0, str(_vendor))

from twinlitho import TwinLitho, Process, PRESETS, geometry, metrics  # noqa: E402
from .solver import margin_inverse  # noqa: E402

__all__ = ['TwinLitho', 'Process', 'PRESETS', 'geometry', 'metrics', 'margin_inverse']

"""Public adapter: sequential trace/retrace rows, earliest crossing and final geometry."""
# Load the bundled inference modules, independent of the working directory.
import sys as _sys
from pathlib import Path as _Path
_src = str(_Path(__file__).resolve().parent / "src")
if _src not in _sys.path:
    _sys.path.insert(0, _src)

from functools import lru_cache
from fusion import Detector as FrozenDetector
from integrated_detector import BASE_THRESHOLD,CLASS_NAMES
from bundle import load,use_cumulative

@lru_cache(maxsize=1)
def weights():return load()

class Detector(FrozenDetector):
    def __init__(self,info):
        models,native=weights()
        super().__init__(info,models,True,native,cumulative=use_cumulative())

"""Track T: does PyTorch's transformer fast path (eval mode, GPU) change t7's evaluation? Rerun t7_by_scan with it off."""
import runpy, sys, torch
from pathlib import Path
torch.backends.mha.set_fastpath_enabled(False)
print("fast path enabled:", torch.backends.mha.get_fastpath_enabled(), flush=True)
sys.argv = ["t7_by_scan.py"]
runpy.run_path(str(Path(__file__).resolve().parent / "t7_by_scan.py"), run_name="__main__")

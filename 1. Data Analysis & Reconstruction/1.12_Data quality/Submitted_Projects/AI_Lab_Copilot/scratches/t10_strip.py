"""Strip a t7 / t9 checkpoint to the weights LiveSecondApex needs (no dense map head), float32."""
import sys, hashlib
from pathlib import Path
import torch
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
ck = torch.load(src, map_location="cpu", weights_only=True)
sd = {k: v.float() for k, v in ck["model"].items() if not k.startswith("dense")}
torch.save({"model": sd, "step": ck.get("step"), "source": src.name}, dst)
print(dst, dst.stat().st_size, hashlib.sha256(dst.read_bytes()).hexdigest())

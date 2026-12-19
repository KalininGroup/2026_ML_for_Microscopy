"""Independent Hillclimb verifier for the binary forecast stream."""
import json
import os
from pathlib import Path

def evaluate(stream, key, start, stop):
    size = 7534
    if not (len(stream)==len(key)==(stop-start)*size and stop>start):
        raise ValueError("bad length")
    if any(b&3 for b in stream[size-1::size]):
        raise ValueError("nonzero padding")
    counts = {}
    for k in range(start,stop):
        i = (k-start)*size
        p,t = (int.from_bytes(x[i:i+size],"big") for x in (stream,key))
        counts[str(k)] = (p^t).bit_count()
    return dict(score=sum(counts.values())/(60270*len(counts)), instances=counts)

if __name__=="__main__":
    root = Path(__file__).parent/"hidden"
    result = evaluate(Path("output.bin").read_bytes(),(root/"target.bin").read_bytes(),
                      *json.loads((root/"range.json").read_text()))
    Path(os.environ["HILLCLIMB_RESULT"]).write_text(json.dumps(result))

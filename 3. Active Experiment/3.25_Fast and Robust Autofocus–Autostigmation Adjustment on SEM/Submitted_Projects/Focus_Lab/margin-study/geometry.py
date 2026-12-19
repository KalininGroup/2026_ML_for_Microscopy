"""Independent post-run check of the boundary-flag diagnostic by counting queries."""
from pathlib import Path
import numpy as np, csv, os
p=Path(os.environ.get("SEM_WORK",Path(__file__).resolve().parent/"results"))
with (p/"native_interface.csv").open() as f: native={r["volume"]:r for r in csv.DictReader(f)}
summary=[]
for file in sorted((p/"episodes").glob("*.npz")):
    with np.load(file) as a:
        st=a["starts"].astype(int)
        h=int(st.max())
        assert h in (3,4,5) and len(st)==(2*h+1)**3 and len(np.unique(st,axis=0))==len(st)
        # One reset, floor(r/2)+2 per positive edge at distance r,
        # h-2 width probes and a final move to the inferred centre.
        count=1+(((h-st)//2)+2).sum(axis=1)+(h-2)+1
        arm=a["arms"].tolist().index("metadata")
        runs=a["results"][:,arm];codes=a["reasons"].tolist()
        for b,cap in enumerate(a["budgets"]):
            stop=runs[b,:,5]
            ok=(runs[b,:,:3]==0).all(axis=1)&(stop==codes.index("metadata"))
            assert np.array_equal(ok,count<=cap)
            assert np.array_equal(runs[b,:,3],np.minimum(count,cap))
            if cap==25:
                ref=native[file.stem]
                assert int(ref["exact"])==sum(ok) and int(ref["truncated"])==sum(~ok)
    summary.append(dict(volume=file.stem,width=2*h+1,n=len(st),min_count=min(count),worst=max(count),timeout25=sum(count>25)))
assert len(summary)==40
with (p/"geometry.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
print("Closed-form counts verified",7*sum(x["n"] for x in summary),"episodes")

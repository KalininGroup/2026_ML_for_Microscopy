"""Post-hoc full-field check of the long-budget candidate, no retuning."""
from concurrent.futures import ProcessPoolExecutor
from active_eval import score, write, build, records

if __name__=="__main__":
    c,n,p = build()
    fixed = next(r for b,k,_,r in records(c,n) if b==51.2 and k=="planes")
    args = [(c,n,p,(51.2,k,0),fixed if k=="grid" else None,True)
            for k in ("grid","transfer","fusion")]
    with ProcessPoolExecutor(3) as pool:
        write("full51.csv",[r for pair in pool.map(score,args) for r in pair])

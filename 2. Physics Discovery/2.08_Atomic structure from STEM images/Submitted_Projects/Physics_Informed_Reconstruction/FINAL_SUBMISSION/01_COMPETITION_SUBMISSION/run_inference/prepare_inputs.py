"""Prepare blind inference inputs from the official HF parquet (knc6/microscopygpt-c2db-stem).
Reads ONLY the columns id, question, image (the answer and messages columns are never loaded), writes one PNG per
sample plus MANIFEST.json rows {id, question, image, image_sha256} and IDS.json (official id order).
Requires pyarrow >= 20 (pyarrow 19 fails on this parquet with "Repetition level histogram size mismatch";
verified with pyarrow 26.0.1).
usage: python prepare_inputs.py test-00000-of-00001.parquet OUT_DIR [LIMIT]"""
import sys,json,hashlib
from pathlib import Path
import pyarrow.parquet as pq
def main(src,out,limit=None):
    out=Path(out);(out/'images').mkdir(parents=True,exist_ok=True)
    t=pq.read_table(src,columns=['id','question','image']).to_pylist()
    if limit:t=t[:int(limit)]
    rows=[]
    for r in t:
        b=r['image']['bytes'];h=hashlib.sha256(b).hexdigest();p=f'images/{h[:24]}.png'
        (out/p).write_bytes(b);rows.append(dict(id=r['id'],question=r['question'],image=p,image_sha256=h))
    (out/'MANIFEST.json').write_text(json.dumps(rows,indent=0));(out/'IDS.json').write_text(json.dumps([r['id'] for r in rows]))
    print(len(rows),'samples ->',out)
if __name__=='__main__':main(*sys.argv[1:4])

"""Development pass on Zhang blocks 1 and 2 only. Usage: python -E -B dev.py   (needs ZHANG118). Writes dev_rows.json."""
import json
from pathlib import Path
import rank118 as K
get=K.R.frames();rows=[];infos=[]
for b in(1,2):
    r,i=K.block_rows(get,b);rows+=r;infos.append(i);print(i,flush=True)
Path(__file__).with_name('dev_rows.json').write_text(json.dumps(dict(blocks=infos,rows=rows)))

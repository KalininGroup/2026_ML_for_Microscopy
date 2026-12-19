import json,os,runpy,subprocess
from pathlib import Path
m=runpy.run_path(os.environ.get("HILLCLIMB_SOLUTION","solution.py"))['method']
Path('output.json').write_text(json.dumps(m))

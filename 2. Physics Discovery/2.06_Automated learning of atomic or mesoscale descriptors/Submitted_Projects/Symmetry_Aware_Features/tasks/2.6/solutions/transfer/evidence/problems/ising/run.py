import os,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(os.environ.get("HILLCLIMB_SOLUTION","solution.py")).resolve().parent))
import solution
Path('output.json').write_text(json.dumps(solution.calls))

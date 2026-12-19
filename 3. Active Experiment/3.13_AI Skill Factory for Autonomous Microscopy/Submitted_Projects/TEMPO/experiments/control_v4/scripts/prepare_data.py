import json
from pathlib import Path
from tests.unit.test_controls import calibrated
Path('results/bias.json').write_text(json.dumps(calibrated(),indent=2))

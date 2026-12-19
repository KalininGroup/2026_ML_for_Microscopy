# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""N1 (PROTOCOL-NORMALIZATION.md): B without the per-feature rank normalization. Everything else is unchanged."""
import os
import sys
from pathlib import Path

import numpy as np

os.environ["EXTRA"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b

b._rango01 = lambda canal: canal.astype(np.float32)  # the only change
Metodo = b.Metodo

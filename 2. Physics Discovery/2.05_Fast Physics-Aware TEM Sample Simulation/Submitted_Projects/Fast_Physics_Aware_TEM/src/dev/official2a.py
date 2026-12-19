"""The official evaluation of the second track on the running twin (option A) for one specimen; the twin listens on $TWPORT."""
import json, os, sys
from pathlib import Path
from mlm3 import hrtem as h
v, s, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tw = h.source(port=int(os.environ["TWPORT"])); assert tw.backend == "edmore"
r = h.evaluate(h.load_solution(v).enhance, seed, [s], 2, twin=tw); Path(out).write_text(json.dumps(r, default=float))

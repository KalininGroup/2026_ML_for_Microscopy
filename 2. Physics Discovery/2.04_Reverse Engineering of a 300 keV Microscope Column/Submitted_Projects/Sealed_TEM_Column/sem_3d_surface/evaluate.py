#!/usr/bin/env python
"""Challenge 3.23: run a solution as the organisers do, and score it (see mlm3/sem/evaluate.py).

    python sem_3d_surface/evaluate.py --solution my_team/solution.py --task S2-a --seeds 3 7 12
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlm3.sem.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()

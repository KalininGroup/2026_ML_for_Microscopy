"""Find the organizers' library (MLM3_Challenges) and EDMORE, as acquisition/stacks.py does.

Looks next to this repo, or in the folders named by the MLM3 and EDMORE environment variables.
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def mlm3():
    """Import and return mlm3.sem."""
    root = Path(os.environ.get("MLM3", REPO_ROOT.parent / "MLM3_Challenges"))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault("EDMORE", str(REPO_ROOT.parent / "EDMORE"))
    import mlm3.sem as sem
    return sem


def task_spec(task):
    """The task's row of S2_TASKS or S3_TASKS."""
    mlm3()
    from mlm3.sem.score import S2_TASKS, S3_TASKS
    spec = {**S2_TASKS, **S3_TASKS}.get(task)
    if spec is None:
        raise ValueError("unknown task: %s (S2-a ... S2-d, S3-a ... S3-d)" % task)
    return dict(spec)

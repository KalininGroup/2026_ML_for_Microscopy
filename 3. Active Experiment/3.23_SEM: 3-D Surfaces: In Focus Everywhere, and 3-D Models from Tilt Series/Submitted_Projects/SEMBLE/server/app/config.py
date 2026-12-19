"""Settings. Everything can be overridden with environment variables."""
import os
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVER_DIR.parent

DATA_DIR = Path(os.environ.get("SERVER_DATA_DIR", SERVER_DIR / "data"))
JOBS_DIR = DATA_DIR / "jobs"

# Bump when the output of a pipeline changes: it is part of the job id, so old cached results are not reused.
PIPELINE_VERSION = "3"   # 2: Petar's S2 code with the web app parameters passed on; 3: real S3 (reconstruction/s3.py)

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "500"))
JOB_WORKERS = int(os.environ.get("JOB_WORKERS", str(max(1, (os.cpu_count() or 2) - 1))))
JOB_EXECUTOR = os.environ.get("JOB_EXECUTOR", "process")  # "process" or "thread"
JOB_TTL_HOURS = float(os.environ.get("JOB_TTL_HOURS", "72"))
CORS_ORIGINS = [o for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",") if o]

# A real focus stack (a folder with meta.json and frames/) for the S2 example. Unset or missing: the example is a mock.
EXAMPLE_S2_DIR = os.environ.get("EXAMPLE_S2_DIR", "")

# Model size for the first view in the browser (the full model is always available as model.ply).
DEFAULT_LOD_FACES = 150_000

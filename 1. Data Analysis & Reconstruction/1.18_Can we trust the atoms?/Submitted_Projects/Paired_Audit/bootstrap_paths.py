"""One portable entry point. Francisco Angulo de Lafuente, MIT."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parent
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.path[:0]=[str(ROOT/'vendor'/'starter'/'src'),str(ROOT/'vendor'/'pixelflow'),str(ROOT)]


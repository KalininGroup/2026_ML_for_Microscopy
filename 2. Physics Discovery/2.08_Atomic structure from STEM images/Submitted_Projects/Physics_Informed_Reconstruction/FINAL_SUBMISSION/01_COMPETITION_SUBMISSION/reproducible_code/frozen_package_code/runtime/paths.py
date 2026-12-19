from pathlib import Path
import shutil,json,csv,hashlib,gzip,sys,os
H=next(Path('..').glob('Hack*CS*1'),Path('handoff'))
D={7:Path('01_oof_training_candidates')};B=next(Path('..').glob('05*/11*joint*'),Path('00_baseline'));R=Path('00_baseline');V=B.parent;M=next(Path('..').glob('03_phys*'),R);P=next(Path('..').glob('04B2*analysis'),R);A=next(H.glob('07*'),Path('validation_data'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

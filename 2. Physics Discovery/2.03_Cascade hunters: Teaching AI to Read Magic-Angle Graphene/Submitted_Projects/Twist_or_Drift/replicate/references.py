"""Optionally obtain two public twist labels only after generating both forecasts."""
from pathlib import Path
import argparse,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduce import SOURCE, REV
FILES={
    'experiment/zhang2026/meta.json':'d4c56154ea5dc1f3909d308208c544cc3a9f9d473c9c872eefb0b44d24f3dcaf',
    'experiment/choi2021natphys/meta.json':'87aa28a0d472f90f9817f7fae3faf12c9a5755e68ea17b6881ef5f7e9dda8945'
}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--download',action='store_true')
    group.add_argument('--data',type=Path)
    a=p.parse_args()
    for f in ('.scratch-experiment','chemical/locked/forecast.json','holdout/blind/receipt.json','holdout/blind/locked.json'):
        if not (ROOT/f).is_file():p.error('Run bash replicate/chemical.sh forecast in the working copy first.')
    base=ROOT/'work/reference_labels' if a.download else a.data.resolve()
    if a.download:
        from huggingface_hub import snapshot_download
        snapshot_download(SOURCE,repo_type='dataset',revision=REV,allow_patterns=list(FILES),local_dir=base,token=False)
    for file,h in FILES.items():
        if hashlib.sha256((base/file).read_bytes()).hexdigest()!=h:raise RuntimeError('Reference mismatch in '+file)
    print('Reference directory',base)
if __name__=='__main__':main()

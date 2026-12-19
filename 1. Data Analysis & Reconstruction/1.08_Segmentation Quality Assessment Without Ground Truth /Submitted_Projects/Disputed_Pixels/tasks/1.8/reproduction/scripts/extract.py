"""Extract only the challenge TIFFs into a disposable local cache."""
from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
import shutil

ROOT = Path(__file__).resolve().parents[1]
import os
ARCHIVES = Path(os.environ['MASK_ARCHIVES']).resolve()
SEM = Path(os.environ['MASK_SEM']).resolve()
SETS = {'cryo': 'CryoET_Synaptic_Vesicle.zip', 'placenta': 'dataset.zip'}

def extract(job):
    archive, member, out, length = job
    if out.exists() and out.stat().st_size == length:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.partial')
    with ZipFile(archive) as z, z.open(member) as src, tmp.open('wb') as dst:
        shutil.copyfileobj(src, dst, 2**20)
    tmp.replace(out)

if __name__ == '__main__':
    (ROOT / "cache").mkdir(exist_ok=False)
    jobs = []
    for ds, file in SETS.items():
        with ZipFile(ARCHIVES/file) as z:
            for i in z.infolist():
                parts = Path(i.filename).parts
                if len(parts)==3 and '..' not in parts and parts[-1].lower().endswith(('.tif','.tiff')) and not parts[-1].startswith('.'):
                    jobs.append((ARCHIVES/file,i.filename,ROOT/'cache'/ds/parts[1]/parts[2],i.file_size))
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(extract, jobs))
    print('Extracted or verified lengths of',len(jobs),'organizer TIFFs')

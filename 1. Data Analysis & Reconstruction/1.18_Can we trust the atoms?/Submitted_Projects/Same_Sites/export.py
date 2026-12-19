"""Copy the release candidate to a folder outside the working tree: tracked files plus new untracked ones, without git
history, without the unscored fallback/ draft, the pitch folder, the development timeline and six review receipts that record account details. Usage: python -E -B export.py <empty destination folder>"""
import subprocess,shutil,sys,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent;dest=Path(sys.argv[1]).resolve()
assert root not in dest.parents and dest!=root and (not dest.exists() or not any(dest.iterdir())),'destination must be an empty folder outside the repository'
ls=lambda *a:subprocess.run(['git','-c','core.quotepath=off','ls-files','-z',*a],cwd=root,capture_output=True,check=True).stdout.decode('utf-8').split('\0')
SKIP=('fallback/','studies/pitch/','docs/Timeline.md')+tuple('studies/%s/reviews/%s.json'%(a,b) for a in ('cells','identity','neighbours') for b in ('Cross','Independent'));files=sorted({f for f in ls()+ls('--others','--exclude-standard') if f and not f.startswith(SKIP) and (root/f).is_file()})
man={}
for f in files:
    (dest/f).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/f,dest/f);man[f]=hashlib.sha256((dest/f).read_bytes()).hexdigest()
head=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True).stdout.strip()
(dest/'RELEASE-FILES.json').write_text(json.dumps(dict(built_from_commit=head,excluded=list(SKIP),files=man),indent=1))
print('%d files copied to %s, built on %s'%(len(files),dest,head[:7]))

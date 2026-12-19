"""Verify the frozen baseline from the repository root without editing tracked files."""
from pathlib import Path
import csv, gzip, hashlib, json, shutil, subprocess, sys, tempfile
if not __debug__:
    raise SystemExit("Run without -O so scientific assertions stay on.")
root=Path(__file__).resolve().parent
src=root/'studies'/'benchmark'
def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
combo=(src/'Inspect.html').exists()
with tempfile.TemporaryDirectory(prefix='mlm3-') as tmp:
    staged=Path(tmp)/'benchmark'
    shutil.copytree(src,staged)
    assert combo
    if combo:
        table=staged/'evidence/atoms/results/ladder/predictions.csv'
        with gzip.open(str(table)+'.gz','rb') as stored,table.open('xb') as f:
            shutil.copyfileobj(stored,f)
        expected=json.loads((staged/'Files.json').read_bytes())[table.relative_to(staged).as_posix()]
        assert digest(table)==expected
        frames=rows(staged/'evidence/atoms/results/experimental/frames.csv')
        r=next(v for v in frames if v['image_id'].endswith('00003-original'))
        assert int(r['raw_edges'])==47 and int(r['shared_edges'])==40
        assert round(float(r['f1']),3)==.899 and all(float(v['f1'])>=.8 for v in frames)
        assert next(int(v['raw_edges'])-int(v['shared_edges']) for v in frames if v['image_id'].endswith('00006-original'))==0
        flags=rows(staged/'checks/flag_summary.csv')
        for domain,expected in [('experimental',(32,28,28,4,19)),('ladder',(79992,11354,12111,68638,6770))]:
            item=next(v for v in flags if v['domain']==domain and v['level']=='all'and v['tag']=='beyond4')
            assert tuple(int(item[k])for k in ('review','marked','lost_sites','fp_raw','lowconf_marked'))==expected
        table_wei=rows(staged/'study/results/wei/measurements.csv')
        for name,expected in [('wei-0021',(415,415,0)),('wei-0022',(824,801,23))]:
            item=next(v for v in table_wei if v['image_id']==name and v['detector']=='unet')
            assert tuple(int(item[k]) for k in ('raw_edges','shared_edges','lost'))==expected
        print('32 peak warnings: 28 lost sites plus 4 unmatched predictions. Wei 0021 and 0022 verified.')
        assert int(r['raw_edges'])-int(r['shared_edges'])==7
        assert len(frames)==10 and sum(int(v['raw_edges'])-int(v['shared_edges'])for v in frames)==32
        print('Frame 03: 7 of 47 original spacings lost. Ten frames: 32 losses.',flush=True)
    subprocess.run([sys.executable,'-I','-B','-X','utf8','verify.py'],cwd=staged,check=True)
print('Verified the archived benchmark in a temporary working copy.')

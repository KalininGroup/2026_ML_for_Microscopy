"""Offline release checks. No third-party packages, API key or microscope required."""
import csv,hashlib,json,math,re,statistics,sys
from pathlib import Path
from urllib.parse import unquote
ROOT=Path(__file__).resolve().parent
LAB=ROOT/'studies'/'Robustness 325'
def require(ok,where):
    if not ok:raise SystemExit('Mismatch: '+str(where))
def rows(name):
    with (LAB/name).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def check():
    manifest=json.loads((ROOT/'release-sha256.json').read_text(encoding='utf8'))
    for name,want in manifest.items():
        p=(ROOT/name).resolve()
        require(p.is_relative_to(ROOT) and p.is_file(),name)
        with p.open('rb') as f:require(hashlib.file_digest(f,'sha256').hexdigest()==want,name)
    print(len(manifest),'release files verified')
    links=0
    for name in manifest:
        if not name.endswith('.md'):continue
        p=ROOT/name
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
            if link.startswith(('https:','http:','mailto:','#')):continue
            local=(p.parent/unquote(link.split('#')[0])).resolve()
            require(local.is_relative_to(ROOT) and local.exists(),(name,link))
            links+=1
    print(links,'local Markdown links checked')
    for file,detail,keys,metrics in [
        ('stop.csv','stop_volumes.csv',['split','cap','arm'],['exact','strict','seen','exit','travel','requests']),
        ('equal_summary.csv','graft_by_volume.csv',['cap','reserve'],['base','MS','base_strict','MS_strict','equal_cost','cost','base_cost'])]:
        raw=rows(detail)
        for ref in rows(file):
            group=[r for r in raw if all(r[k]==ref[k]for k in keys)]
            require(len(group)==len(set(r['v']for r in group))==40,ref)
            for k in metrics:
                mean=statistics.fmean(float(r[k])for r in group)
                require(math.isclose(float(ref[k]),mean,abs_tol=1e-10),(file,k))
            if file=='stop.csv' and ref['arm'] in ['agreement','ppo']:
                print(ref['split'],ref['cap'],ref['arm'],f"exact {float(ref['exact']):.2%}, strict {float(ref['strict']):.2%}, requests {float(ref['requests']):.2f}")
            if file=='equal_summary.csv':
                require(sum(float(r['MS'])>float(r['base'])for r in group)==int(ref['gain_positive']),ref)
                if ref['reserve']=='4':print('PPO return',ref['cap'],f"{float(ref['MS']):.2%}")
    for r in rows('joint.csv'):
        require(math.isclose(float(r['common_gain'])+float(r['exclusive_gain']),float(r['exact_gap']),abs_tol=1e-10),r)
    print('Checks passed. These checks cover saved data and arithmetic, not fresh acquisitions.')
if __name__=='__main__':check()


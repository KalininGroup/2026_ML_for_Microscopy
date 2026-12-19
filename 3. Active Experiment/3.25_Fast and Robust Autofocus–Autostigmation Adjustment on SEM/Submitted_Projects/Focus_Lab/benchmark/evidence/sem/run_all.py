from pathlib import Path
import sys,json,subprocess,concurrent.futures,os
here=Path(__file__).resolve().parent
def run(args):
    field,data,out=args
    command=[sys.executable,'-I','-B',str(here/'ranges.py'),str(data),str(out),field]
    subprocess.run(command,check=True)
if __name__=='__main__':
    data,out=map(Path,sys.argv[1:3])
    selected=json.loads((here/'selection.json').read_bytes())['selected']
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,[(v,data.resolve(),out.resolve()) for v in selected]))
    subprocess.run([sys.executable,'-I','-B',str(here/'score.py'),str(out),str(out/'summary')],check=True)

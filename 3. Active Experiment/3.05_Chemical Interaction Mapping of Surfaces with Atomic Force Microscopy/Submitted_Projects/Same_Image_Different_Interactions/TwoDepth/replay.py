"""Replay from ordinary reports only. Standard library, no vendor installation required."""
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
if sys.version_info<(3,11)or not __debug__:
    raise RuntimeError('Use CPython 3.11+ with assertions enabled.')
from fractions import Fraction as F
from certificate import matrix, certify, load_loss, score
from settings import HEIGHTS
from receipt import check_inputs, read, seal, sha, ORDER, adjudicate, summarize
from route import plan

def main():
    result=Path(sys.argv[1]).resolve()if len(sys.argv)>1 else BASE/'records'
    pre=check_inputs()
    assert read(result/'inputs.json')==pre['tables']
    assert read(result/'seal.json')==seal(result,[
        p for p in result.rglob('*')if p.is_file()and p!=result/'seal.json'])
    timing=read(result/'timing.json')
    assert timing['lock']==sha(BASE/'LOCK.json')
    assert not timing['failed_sessions'] and timing['order']==list(ORDER)
    assert timing['release_sha256']==read(BASE/'LOCK.json')['runtime_sha256']
    assert timing['batch_through_grading_ns']>=sum(timing['host_ns'].values())+sum(
        timing['validation_ns'].values())+timing['batch_preparation_ns']
    assert read(result/'blind-seal.json')['files']==seal(result,[p for k in ORDER for p in (result/k).iterdir()])
    print('Rechecking every rational penalty from the locked coefficients.',flush=True)
    common=matrix()
    for key,h in HEIGHTS.items():
        assert certify(key,common)==load_loss(key)
        assert score(key,[F(0)]*len(h))['proposal']=='WITHHOLD'
    rows={}
    for key in ORDER:
        sub=result/key
        row=adjudicate(result,key)
        rows[key]=row
        marks=read(sub/'stamps.json')
        names=[k for k,v in marks]
        assert names==['code_ready','opened','reset_begin','reset_end']+[
            f'command_{j+1}'for j in range(row['paid_cmds'])]+['closed','raw_saved','decision_saved']
        wall=timing['host_ns'][key]
        assert 0<marks[0][1] and all(u[1]<v[1]for u,v in zip(marks,marks[1:]))and wall>=marks[-1][1]
        q=row['certificate']
        print(key,row['decision'],row['paid_cmds'],'commands,',round(row['simulator_s'],9),
              'simulated s,',round(wall/1e9,6),'recorded host s')
        print('  paired Hz',row['paired_Hz'])
        print('  continuous lower bounds (micro-eV)',q.get('guaranteed_lower_ueV'))
        print('  pair discrepancy <=',row['receiver']['max_pair_abs_error_Hz_le'],'Hz')
    assert summarize(rows)==read(result/'decisions.json')
    print('Verified. Joint test', 'PASS' if summarize(rows)['accept'] else 'FAIL OR WITHHELD')
if __name__=='__main__':
    main()

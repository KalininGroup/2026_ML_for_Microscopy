"""Offline replay with no vendor code or data. Use Python 3.11+ with assertions."""
import sys
from pathlib import Path
from datetime import datetime
if not __debug__ or sys.version_info<(3,11):
    raise RuntimeError('Requires CPython 3.11+ with assertions.')
sys.path.insert(0,str(Path(__file__).resolve().parent))
from judge import (ROOT,ORDER,SLOTS,header,read,digest,seal,rawfiles,
                   check_truth,matched_grade,summarize)
from certificate import matrix,certify,load_loss


def main():
    location=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'records'
    lock,model=header()
    assert model==read(location/'roster.json')
    items=[p for p in location.rglob('*') if p.is_file() and p!=location/'seal.json']
    assert read(location/'seal.json')==seal(location,items)
    marks=read(location/'forecast-seal.json')
    assert marks['files']==seal(location,rawfiles(location))
    t=read(location/'timing.json')
    assert t['order']==list(ORDER)
    assert t['lock_sha256']==digest(ROOT/'LOCK.json') and t['vendor_sha256']==lock['vendor_sha256']
    assert t['through_grading_ns']>t['through_forecasts_ns']>=t['preparation_ns']+sum(t['worker_ns'].values())
    assert datetime.fromisoformat(t['utc_start'])<=datetime.fromisoformat(marks['utc'])<=datetime.fromisoformat(t['utc_finish'])
    print('Checking all R1 certificate rows and continuous losses.',flush=True)
    operators=matrix()
    for arm in ('two','five'):
        assert certify(arm,operators)==load_loss(arm)
    inputs=read(location/'inputs.json')
    assert set(inputs)==set(SLOTS)
    for s,table in inputs.items():
        assert table['checked_knots']==1204
        check=table['input_span_Hz']<5.99 and table['max_z_slope_Hz_A']<99 and float(table['max_knot_error_Hz_le'])<1e-10
        assert table['admitted']==check
    truth={s:check_truth(model[s]) for s in SLOTS}
    assert read(location/'truth.json')==truth
    print('Energy truth and continuous maximum enclosures in A')
    for s,d in truth.items():
        print(s,d['plane'],d['truth'],d['all_maximizers_enclosed_A'],'TV <=',d['max_common_box_TV_upper'])
    rows={}
    for k in ORDER:
        row=matched_grade(k,location,model,truth,inputs,t['failed'])
        rows[k]=row
        if k in t['failed']:
            print(k,'procedure failure',t['failed'][k])
            continue
        stamp=read(location/k/'stamps.json')
        assert [name for name,v in stamp]==['code_ready','opened','reset_begin','reset_end']+[
              'command_'+str(j+1) for j in range(row['paid_commands'])]+['closed','raw_saved','decision_saved']
        assert 0<stamp[0][1] and all(a[1]<b[1] for a,b in zip(stamp,stamp[1:]))
        assert stamp[-1][1]<=t['worker_ns'][k]
        assert abs(row['elapsed_s']-row['charged_ticks']/30000)<1e-9
        print(k,row['outcome'],row['decision'],row['work_lower_ueV'],row['paid_commands'],
              'commands',row['charged_ticks']/30000,'simulated s',t['worker_ns'][k]/1e9,'host s')
    totals=summarize(truth,rows)
    assert totals==read(location/'result.json')
    for a,v in totals['arms'].items():
        print(a,v)
    print('Verified. Joint success',totals['joint_success'])


if __name__=='__main__':
    main()

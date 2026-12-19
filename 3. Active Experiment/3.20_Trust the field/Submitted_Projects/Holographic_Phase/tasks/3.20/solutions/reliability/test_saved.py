"""Audit saved outcomes without running a new acquisition or decision rule."""
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def check_panel(d):
    histories = load(d/'history.json')
    assert len(histories)==96
    digests = None
    for key in ('time','fixed4','fixed16','noise','reference','online','starter'):
        r=load(d/(key+'.json'))
        rows, s = r['rows'], r['summary']
        fingerprints = [x['digest'] for x in rows]
        if digests is None:
            digests=fingerprints
        assert digests==fingerprints and len(set(digests))==96
        eligible = [x for x in rows if x['decision']=='accept']
        assert len(eligible)==s['accepted']>0
        assert s['wrong']==sum(abs(x['truth']-x['estimate_rad'])>.03 for x in eligible)
        assert s['score']==s['accepted']-2*s['wrong']
        assert s['object_frames']==s['reference_frames']==sum(x['object_frames'] for x in rows)
        assert s['mean_frames']==2*s['object_frames']/96
        assert abs(s['interval_coverage']-sum(x['lower_rad']<=x['truth']<=x['upper_rad'] for x in rows)/96)<1e-10
        if key in ('time','reference','noise'):
            assert s['accepted']==48 and s['object_frames']==1536
            assert all(x['total_frames']==32 for x in rows)
        for h,x in zip(histories,rows):
            j=x['look']
            assert x['object_frames']==x['reference_frames']==[4,8,16][j]
            assert x['estimate_rad']==h[j]['estimate_rad']
            assert abs(x['measurement_error_rad']-abs(x['estimate_rad']-x['truth']))<1e-10
            if key=='online':
                assert all(q['decision']=='reacquire' for q in h[:j])
                assert x['decision']==h[j]['decision']!='reacquire'
                if x['decision']=='accept':
                    assert x['risk']<=.03 and x['visibility']>=.08
            if x['mode']=='invisible':
                assert abs(x['truth']-x['twin'])>.06
    return set(digests)


def check_real(d):
    base = load(d/'piston.json')
    candidate = load(d/'guarded.json')
    for key in ('phase','gradient'):
        assert candidate['balanced'][key]<=1.05*base['balanced'][key]
    assert candidate['blocked']['gradient']<=base['blocked']['gradient']
    for arm in ('linear','piston','guarded'):
        for row in load(d/(arm+'.json')).values():
            assert len(set(row['A']+row['B']))==row['object_frames']==row['reference_frames']==14


def check(root):
    assert check_panel(root/'920130').isdisjoint(check_panel(root/'930150'))
    for i in ('1','16'):
        if (root/i).exists():
            check_real(root/i)
    print('Saved checks passed for both synthetic panels and any included magnetite windows.')


if __name__=='__main__':
    import sys
    check(Path(sys.argv[1]))

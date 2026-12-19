"""Verify published aggregate identities, report boundaries and all plotting inputs offline."""
from __future__ import annotations
import csv
from hashlib import sha256
import math
from pathlib import Path
import struct
import sys
from xml.etree import ElementTree as ET

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import evidence as e
from evidence import row, read

MANIFEST='c4f384315aba4eb50ebadea430506e01cc0f8a19a2adb53eb66da22faf684028'


def eq(x,y,atol=1e-10):
    assert math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=atol),(x,y)


def counts(r,names):
    return tuple(int(r[k]) for k in names.split())


def binomial_cdf(k,n,p):
    """Exact finite-sample formula in floating point, used for small counts only."""
    assert 0<=k<n<=640 and k<100
    return math.fsum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))


def integrity():
    assert sha256((e.DATA/'manifest.csv').read_bytes()).hexdigest()==MANIFEST
    for name in e.registry():read(name)
    assert len(e.registry())==46
    for name in e.SCALAR_SHA:e.scalar_read(e.SCALAR_DIR,name)
    print('PASS 46 aggregate source files and seven separate starter-setting tables.')


def charts():
    data=e.plot_data()
    assert len(data)==8
    for name,rows in data.items():
        assert (BASE/'figures'/(name+'.csv')).read_bytes()==e.emit(rows),name
    assert len(data['ambiguity'])==128
    for marker,delta in [('A',-40.),('B',40.)]:
        def mean(column,region):
            values=[v[column] for v in data['ambiguity'] if v['region_in_rows_42_to_84']==region]
            assert len(values)==32
            return sum(values)/32
        for part,expected in [('specimen',delta),('path',-delta)]:
            column=f'{part}_{marker}_mrad'
            eq(mean(column,'right')-mean(column,'left'),expected)
        for v in data['ambiguity']:
            assert v[f'specimen_{marker}_mrad']+v[f'path_{marker}_mrad']==v['combined_mrad']==0
    assert 2*30<2*40
    err=[60*math.sin(6*math.pi*x/128) for x in range(128)]
    contrast=(sum(err[80:112])-sum(err[16:48]))/32
    eq(contrast,35.94754781838937)
    assert contrast>30 and max(abs(err[k])+10*abs(k-63.5)/64 for k in range(8,120))<80
    assert max(.5*abs(err[k+1]-err[k-1])+10/64 for k in range(8,120))<16
    for key in ('phase','reporting','acquisition','reference','scalar','ambiguity'):
        prefix=BASE/'figures'/key
        b=prefix.with_suffix('.png').read_bytes()
        assert b[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',b[16:24])==(1920,1080)
        tree=ET.parse(prefix.with_suffix('.svg')).getroot()
        assert tree.tag.endswith('}svg') and tree.get('viewBox')=='0 0 1152 648'
    print('PASS six 1920 × 1080 images, six vector files, eight chart tables and exact opposing phase ramps.')


def maps():
    for family in ('phase','repeat'):
        for v in read(family+'/summary.csv'):
            n,ok,nominal,lost,kept,rejected=counts(v,'attempts valid nominal invalid assessed withheld')
            assert 0<=int(v['stress_valid'])<=ok<=nominal<=kept<=n
            assert ok+lost==kept and rejected+kept==n and int(v['unusable'])==n-ok
            eq(v['useful_fraction'],ok/n)
            if family=='phase':assert counts(v,'object reference')==(16*n,16*n)
            else:assert int(v['frames'])==32*n
    for v in read('display/maps.csv'):
        n,a,b,c=counts(v,'paid_attempts nominal_complete complete forced30_complete')
        assert int(v['frames'])==32*n and n>=a>=b>=c>=0
        assert (v['same_resolution']=='True')==(v['map']!='narrow_prior')
    scored=e.phase_data()
    for study,values in [('phase',(328,488,615,824)),('repeat',(345,497,566,780)),('display',(239,320,388,489))]:
        selected=[r for r in scored if r['panel']==study and r['population']=='changing']
        assert tuple(r['valid'] for r in selected)==values
        assert all(r['paid_fields']==(960 if study=='display' else 1600) for r in selected)
        print(study,'valid changing maps, weighted / physical / linear / adaptive',values)
    first=read('phase/decision.json')
    assert not first['primary'] and not first['gates']['static']
    assert all(v for k,v in first['gates'].items() if k!='static')
    get=lambda g,a:row('phase/summary.csv',law=g,arm=a,subset='attempted')
    g=lambda a:float(get('all',a)['mean_normalized_error'])
    eq(first['static_error_ratio_vs_weighted'],float(get('static','adaptive')['mean_normalized_error'])/float(get('static','weighted')['mean_normalized_error']))
    eq(first['relative_error_reduction']['observed'],1-g('adaptive')/g('local'))
    eq(first['absolute_valid_gain']['observed'],(1608-1407)/2400)
    second=read('repeat/decision.json')
    assert not second['primary']
    assert [e.maps('repeat',z,'gate_adaptive')[0]-e.maps('repeat',z,'adaptive')[0] for z in ('static','fast','sharp','main')]==[5,-26,-25,-46]
    assert [e.maps('display',z,'switched')[0]-e.maps('display',z,'adaptive')[0] for z in ('starter','static','fast','sharp','mix')]==[45,7,-14,-14,24]
    r=row('display/mix_bounds.csv',group='fast+sharp',arm='linear',reference='adaptive')
    eq(r['gain'],(388-489)/960)
    assert float(r['low'])<0<float(r['high'])
    r=row('display/mix_bounds.csv',group='fast+sharp',arm='physical3',reference='adaptive')
    eq(r['gain'],(320-489)/960)
    assert float(r['high'])<0
    low=[]
    for g in ('fast','sharp'):
        candidates=[r for r in read('repeat/bounds.csv') if r['law']==g]
        assert len(candidates)==19
        lower=min(float(r['lower_all_ordered']) for r in candidates)
        low.append(lower)
        winner=max(candidates,key=lambda r:int(r['alternative']))
        assert winner['comparator']=='linear'
        assert int(winner['adaptive'])==e.maps('repeat',g,'adaptive')[0]
        assert int(winner['alternative'])==e.maps('repeat',g,'linear')[0]
        eq(lower,winner['lower_all_ordered'])
        switched=row('repeat/ablation_bound.csv',law=g)
        assert float(switched['lower_all_ordered'])<0
    eq(sum(low)/2,.04212309479903065)
    print('PASS full-map counts, correct cohorts, static losses, point estimates and switch tradeoffs.')


def display():
    t=read('tiles/verdict.json')
    assert not t['accepted'] and t['paired']['physical']['net_tiles']==64
    for method,bad in [('hazard_constant',39),('upper_info',23)]:
        r=row('tiles/summary.csv',law='all',method=method)
        assert counts(r,'cap attempts issued invalid_fields')==(4,2400,2059,bad)
        eq(r['useful'],(2059-bad)*4/(2400*49))
    trial=read('display/verdict.json')
    assert not trial['primary'] and not trial['supported_models'] and not trial['certified_k']
    assert counts(trial,'setup_frames test_frames')==(102400,61440)
    approved=read('display/summary.csv')
    assert len(approved)==120 and len(set(r['arm'] for r in approved))==24
    for r in approved:
        assert counts(r,'issued failed useful_tiles offered_k')==(0,0,0,0)
        assert r['conditional_failure']==r['conditional_coverage']==''
        assert r['withheld']==r['attempts']
    for r in read('display/sensitivity.csv'):
        n,k,u,f=counts(r,'attempts offered_k issued failed')
        assert f<=u<=n and n-u==int(r['withheld']) and int(r['useful_tiles'])==k*(u-f)
        assert counts(r,'object reference')==(16*n,16*n)
        eq(r['useful_fraction'],k*(u-f)/(49*n))
    data=e.reporting_data()
    for k,expected in [(4,[0,0,12,6,18]),(13,[1,0,52,28,81])]:
        observed=[r for r in data if r['forced_tiles']==k]
        assert [r['failed'] for r in observed]==expected
        for r in observed[:-1]:eq(binomial_cdf(r['failed'],r['eligible'],r['one_sided_upper95']),.05)
    assert binomial_cdf(16,640,.05)<=.05/24<binomial_cdf(17,640,.05)
    assert .05/24<binomial_cdf(22,640,.05)<.05
    b=read('display/forced-bounds.csv')
    assert len(b)==384
    for r in b:
        if r['k']=='13' and r['floor']=='48' and r['law']=='fast':
            assert float(r['risk_lower_sim'])>.05
    print('PASS two separate tile studies. Latest issued zero. Forced 4 and 13 spoiled 18 and 81 out of 1,920.')


def acquisition():
    for group in ('matched','protection','boost','union'):
        for v in read(group+'/summary.csv'):
            n,issued,wrong,vulnerable,f,o,r=counts(v,'attempts issued wrong vulnerable frames object_frames reference_frames')
            assert n==issued+int(v['refused' if group in ('matched','protection') else 'withheld'])
            assert 0<=wrong<=vulnerable<=issued and f==2*r==2*o and 2*n<=f<=32*n
            eq(v['issue_rate'],issued/n)
            if issued: eq(v['wrong_per_issue'],wrong/issued)
            else:assert v['wrong_per_issue']==''
    get=lambda arm:row('matched/summary.csv',scope='eight',arm=arm)
    for a,b in [('matched',(8113,72,467208)),('starter',(9222,103,450680)),('compact',(8002,2,398944)),
                ('pair_compact',(8002,523,398944)),('quadratic',(8016,2,460992)),('projection',(7798,2,407680))]:
        assert counts(get(a),'issued wrong frames')==b
    for control in ('matched','quadratic'):
        q=row('matched/bootstrap.csv',scope='eight',trial='compact',comparator=control,metric='frame_saving')
        eq(q['value'],1-int(get('compact')['frames'])/int(get(control)['frames']))
        assert 0<float(q['low'])<float(q['value'])<float(q['high'])
    v=read('matched/verdict.json')
    assert v['primary'] and v['learning'] and not v['bootstrap_gap_within_one_point']
    m=row('matched/comparisons.csv',scope='eight',trial='compact',comparator='pair_compact')
    assert counts(m,'both_issued same_look_common trial_only comparator_only frames_saved')==(8002,8002,0,0,0)
    q=row('matched/comparisons.csv',scope='official',trial='compact',comparator='projection')
    assert counts(q,'both_issued trial_only comparator_only frames_saved')==(1145,0,0,-8272)
    r=read('protection/verdict.json')
    assert not r['primary'] and r['step_compact_misses']==r['step_rescued']==228
    rescue=row('protection/summary.csv',scope='nine',arm='rescue')
    brightness=row('protection/summary.csv',scope='nine',arm='rescue_bright')
    point=row('protection/bootstrap.csv',scope='nine',trial='rescue',comparator='rescue_bright',metric='frame_saving')
    eq(1-int(rescue['frames'])/int(brightness['frames']),point['value'])
    assert 0<float(point['low'])<float(point['value'])<.01<float(point['high'])<.05
    for folder,arm in [('boost','boost'),('union','union')]:
        outcome=read(folder+'/decision.json')
        assert not outcome['primary']
        a=row(folder+'/summary.csv',group='nine',arm=arm)
        b=row(folder+'/summary.csv',group='nine',arm='rescue')
        eq(outcome['comparators']['scheduled']['observed'],1-int(a['frames'])/int(b['frames']))
    print('PASS matched and follow-up controllers. Reconstruction and forecasting contrasts remain separate.')


def scalar():
    data=e.plot_data()
    def record(g,m):
        q=next(r for r in data['scalar'] if r['setting']==g and r['method']==m)
        return counts(q,'issued wrong vulnerable frames')
    for m in ('arithmetic16','pooled16','weighted16','projection48','wait48'):
        assert record('default',m)==(600,0,19,19200)
    assert record('default','wait')==record('default','compact')==(0,0,0,19200)
    assert record('high50','wait')==(600,0,6,19200)
    assert record('high50','projection48')==(600,5,30,9600)
    for r in data['information']:
        for t in (48,64):
            assert r['maximum']<t or r['minimum']>=t
            assert int(r['passed'+str(t)])==(600 if r['minimum']>=t else 0)
    v=e.scalar_read(e.SCALAR_DIR,'decision.json')
    assert v['primary'] and not v['demo'] and not v['default_fixed_superiority']
    print('PASS starter generator. Threshold 48 restored the 600 default reports but failed the brighter condition.')


def reference():
    origin=lambda v:row('reference/gauge.csv',method='amplitude',radius=64,group='all',condition=v)
    before,after=[float(origin(v)['contrast']) for v in ('reference','separate_peaks')]
    assert before<0<after
    eq(after-before,origin('separate_peaks')['change'])
    eq(origin('same_frequency_support')['relative'],2*math.pi*232/463)
    eq(1000*float(origin('origin_restored')['change']),-.8870419827642362)
    q=e.spatial_data()
    assert all(d['withheld']==d['pairs']==38 and d['recorded_frames']==76 and d['new_frames']==0 for d in q)
    eq(q[-1]['max_derivative_change_mrad_per_pixel'],97.51277274379691)
    print('PASS separate origin and spatial assignment checks. Physical sign unknown.')


if __name__=='__main__':
    if not __debug__:raise SystemExit('Keep assertions enabled.')
    for check in (integrity,charts,maps,display,acquisition,scalar,reference):check()
    print('Verified aggregate identities and plotting inputs. No raw reconstruction, fitting or resampling was run.')

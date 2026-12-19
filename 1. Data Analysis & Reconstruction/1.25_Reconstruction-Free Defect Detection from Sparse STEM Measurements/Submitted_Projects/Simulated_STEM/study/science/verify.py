"""Audit the released aggregate tables. No access to trial records or third-party datasets."""
import csv
import hashlib
import math
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
PINS = {
    'receipts.csv': '4a188741aa6e34cb4d7ca45530b3e88c6763fc7fadecfdea1dfc5ed32c2d732c',
    'context/alternative-masks.csv': 'e81646d501dfd553da65214a8988ee5e131e1c2350f25695b479bdfd2177f7f7',
}
FRACTIONS = ('10','15','17.5','20','25')
STEM_PIXELS = 1024**2


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(path):
    with path.open(newline='',encoding='utf8') as src:
        rows = list(csv.DictReader(src))
    assert rows and all(None not in r and None not in r.values() for r in rows), path
    return rows


def get(rows, **key):
    found = [r for r in rows if all(r[k] == str(v) for k,v in key.items())]
    assert len(found)==1, (key,len(found))
    return found[0]


def same(actual, expected):
    assert math.isclose(float(actual),float(expected),rel_tol=1e-10,abs_tol=1e-10),(actual,expected)


def verify_tables():
    for f,h in PINS.items():
        assert digest(DATA/f)==h, f
    result = {}
    for row in table(DATA/'receipts.csv'):
        p = DATA/row['study']/row['table']
        assert p.is_file() and not p.is_symlink() and digest(p)==row['sha256'],p
        name = row['study']+'/'+p.stem
        assert name not in result
        result[name] = table(p)
        assert len(result[name])==int(row['data_rows']),p
    assert len(result)==29
    totals=Counter()
    for name,rows in result.items():
        if not {'truth','calls','hits'}.issubset(rows[0]):continue
        for r in rows:
            h,c,t = [int(r[k]) for k in ('hits','calls','truth')]
            assert 0<=h<=min(c,t)
            for k,x,y in [('recall',h,t),('precision',h,c),('F1',2*h,t+c),('f1',2*h,t+c),
                           ('miss',t-h,1),('false_calls',c-h,1)]:
                if k in r and r[k] and y:
                    same(r[k],x/y)
                    totals[k]+=1
    print('Verified 29 original tables and',sum(totals.values()),'rate and count identities.')
    return result


def check_cnn(d):
    for arm in ('direct','local_marked'):
        for stress in ('pooled','read_noise'):
            passing=[]
            for fraction in FRACTIONS:
                r=get(d['cnn/emseek'],model=arm,stress=stress,percent=float(fraction))
                assert int(r['groups'])==21
                assert int(r['addresses'])==round(STEM_PIXELS*float(fraction)/100)
                if stress=='pooled':
                    assert int(r['truth'])==6266 and float(r['warm_median_ms'])<100
                if float(r['precision'])>=.90 and float(r['recall'])>=.75:
                    passing.append(fraction)
            assert passing==(['20','25'] if stress=='pooled' else [])
    direct,filled=[get(d['cnn/emseek'],model=a,stress='pooled',percent=20.) for a in ('direct','local_marked')]
    effect=get(d['cnn/effects'],subset='screened',n=8,noisy=-1,rule='primary',reference='local_marked')
    same(float(direct['F1'])-float(filled['F1']),effect['F1'])
    assert -.01<float(effect['F1_low'])<0<float(effect['F1_high'])<.01
    assert round(float(filled['warm_median_ms'])-float(direct['warm_median_ms']),2)==19.14
    print('Archived CNNs: first pooled pass at 20%, no noisy-only pass on the tested grid.')


def check_physical(d):
    a=d['confirmation/summary']
    def select(arm,rule='continuous',band='all',view='pooled'):
        return get(a,fraction=20,rule=rule,condition=view,band=band,arm=arm)
    left,right = [select(arm) for arm in ('direct','completed')]
    assert all(int(r['parents'])==564 and int(r['views'])==1128 and int(r['truth'])==48600 for r in (left,right))
    for r in (left,right):
        assert int(r['incidents'])==0
        same(r['blank_upper'],1-.05**(1/144))
    assert int(left['passed'])==350 and int(right['passed'])==334
    delta = [int(left[k])-int(right[k]) for k in ('hits','false_calls','calls')]
    assert delta==[737,350,1087]
    effect=get(d['confirmation/contrasts'],fraction=20,rule='continuous',condition='pooled',metric='f1')
    same(float(left['f1'])-float(right['f1']),effect['gap'])
    assert 0<float(effect['low'])<float(effect['high'])<.01
    for cap,expected in [(1,-2),(10,2),(40,-6),(150,-34)]:
        x,y=[select(arm,'top'+str(cap)) for arm in ('direct','completed')]
        assert int(x['charged_slots'])==int(y['charged_slots'])==1128*cap
        assert int(x['hits'])-int(y['hits'])==expected
    for arm,success,forced in [('direct',30,46),('completed',26,48)]:
        assert int(select(arm,band='one')['passed'])==success
        assert int(select(arm,'top1','one','noisy')['hits'])==forced
    for key,first in [('pooled','15'),('both','17.5'),('blank_aware','20')]:
        matched=[v for v in FRACTIONS if get(d['confirmation/operating'],fraction=v,arm='direct',rule='continuous')[key]=='True']
        assert matched and matched[0]==first
    for v in FRACTIONS:
        for arm in ('direct','completed'):
            r=get(d['emseek/summary'],fraction=v,rule='continuous',arm=arm,stress='pooled')
            assert int(r['parents'])==21 and int(r['truth'])==6266 and float(r['recall'])<.75
    for arm,hits,under150 in [('direct',1790,4882),('completed',1197,4919)]:
        for rule,h in [('continuous',hits),('top150',under150),('top40',1570)]:
            r=get(d['emseek/summary'],fraction=20,stress='pooled',rule=rule,arm=arm)
            assert int(r['hits'])==h
    print('Physical readers: 564-field confirmation, fixed review capacities and negative EMSeek transfer verified.')


def check_other(d):
    for reader,hits in [('cnn_direct',4089),('cnn_completed',5260)]:
        r=get(d['transfer/summary'],percent=20.,rule='top150',method=reader,condition='noisy')
        assert int(r['hits'])==hits and int(r['truth'])==11920
    for arm,h in [('lattice',16),('physical',13),('completed',14),('multiscale',10)]:
        r=get(d['lattice/summary'],law='B',arm=arm,group='sparse',rule='continuous',view='pooled')
        assert int(r['positive_both'])==h and int(r['fields'])==32
    for k,p in [(48,17),(96,19)]:
        assert int(get(d['blanks20/summary'],fraction=20,reader='direct',development=k)['passes'])==p
    for k,p,u in [('48',36,33),('62',36,34),('96',40,38),('second',39,38)]:
        r=get(d['blanks/variation'],reader='direct',development=k)
        assert (int(r['passes']),int(r['upper_passes']))==(p,u)
        assert int(r['setup_positions'])==int(r['setup_blanks'])*209715
    for k,expected in [(48,.10),(62,.48),(96,2.30)]:
        r=get(d['blanks/paired'],trial='second',reader='direct',comparator=k,comparator_reader='direct',variant='noisy')
        same(int(r['delta_hits'])/649520,r['delta_recall'])
        assert round(float(r['delta_recall'])*100,2)==expected
    for r in table(DATA/'context/alternative-masks.csv'):
        same(100*(float(r['first_mean_f1'])-float(r['second_mean_f1'])),r['first_minus_second_pp'])
    print('Transfer, sparse successes, 20- and 40-bank checks and other sampling geometries verified.')


def check_figures(d):
    t=d['timing/times']
    a,b,c,e=[get(t,clock='wall_ms',cell=cell) for cell in 'ABCD']
    assert [round(float(r['parent_median']),2) for r in (a,b,c,e)]==[55.38,154.43,38.83,59.51]
    diff=get(d['timing/contrasts'],clock='wall_ms',first='D',second='C')
    same(float(e['parent_median'])-float(c['parent_median']),diff['difference_ms'])
    assert int(diff['second_faster'])==48 and round(float(diff['difference_ms']),2)==20.68
    assert all(int(r['pass_all'])==384 for r in d['timing/parity-summary'])
    assert [int(get(d['timing/counts'],cell=c)['fallback']) for c in 'CD']==[8,0]
    for name in ('sampling','tradeoff'):
        f=HERE/'figures'/name
        root=ElementTree.parse(f.with_suffix('.svg')).getroot()
        assert root.tag.endswith('svg') and len(list(root.iter()))>150
        raster=f.with_suffix('.png').read_bytes()
        assert raster[:8]==b'\x89PNG\r\n\x1a\n'
        assert [int.from_bytes(raster[i:i+4],'big') for i in (16,20)]==[2400,1440]
    print('Timing arithmetic, SVG structure and PNG dimensions verified.')


def check_public_tables(d):
    """Compare the two five-fraction EMSeek tables to unrounded original rows."""
    guide=(HERE/'EMSEEK.md').read_text(encoding='utf8')
    for fraction in FRACTIONS:
        for mode in ('cnn','physical'):
            if mode=='cnn':
                fields=['precision','recall','F1','mean_error_px','warm_median_ms']
                rows=[get(d['cnn/emseek'],model=a,stress='pooled',percent=float(fraction))
                      for a in ('direct','local_marked')]
                cells=[fraction+'%',format(int(rows[0]['addresses']),',')]
            else:
                fields=['precision','recall','f1','mean_error_px','total_ms']
                rows=[get(d['emseek/summary'],arm=a,rule='continuous',stress='pooled',fraction=fraction)
                      for a in ('direct','completed')]
                cells=[fraction+'%']
            for name in fields:
                def display(row):
                    v=float(row[name])
                    return f'{v:.2f}' if name.endswith('_ms') else f'{v:.3f}'.lstrip('0')
                cells.append(' / '.join(display(r) for r in rows))
            assert '| '+' | '.join(cells)+' |' in guide,(mode,fraction,cells)
    print('All 10 EMSeek rows match archived counts, rates, matched localization and clock values.')


def check_count_bound():
    """A passing count must be inside the stated interval. No experimental input."""
    from fractions import Fraction
    for gate in [Fraction(0),Fraction(64),Fraction(127999,1000),Fraction(128),
                 Fraction(256),Fraction(19200)]:
        lower=int(gate//128)+1
        for n in (1,2,3,4,9,10,140,149,200,201):
            for k in range(1,151):
                # Any feasible hit count is no greater than min(n,k).
                max_hits=min(n,k)
                exact=(128*k>gate and 10*max_hits>=9*k and 4*max_hits>=3*n)
                bounded=(max((3*n+3)//4,lower)<=k<=min(150,(10*n)//9))
                assert exact==bounded,(gate,n,k)
    print('Strict gate and precision/recall count inequalities checked on boundary examples.')


if __name__=='__main__':
    if not __debug__:raise ValueError('Run without optimization.')
    d=verify_tables()
    check_cnn(d)
    check_physical(d)
    check_other(d)
    check_public_tables(d)
    check_count_bound()
    check_figures(d)
    print('PASS. These checks do not regenerate fields, predictions or statistical intervals.')

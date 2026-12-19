"""Descriptive beam returns on a single independently calibrated detector grid."""
from __future__ import annotations

import csv
import io
import re
from decimal import Decimal,localcontext
from statistics import mean

HEADER='instrument session grid units setting trial frame_id role approach x y quality'.split()
ROLES={'target':'up','unchanged':'down','returned':'down'}
ID=re.compile('[A-Za-z0-9][A-Za-z0-9_.-]{0,63}')
TOKEN=re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)')


def number(s):
    if not isinstance(s,str) or len(s)>32 or not TOKEN.fullmatch(s) or Decimal(s).copy_abs()>1_000_000:
        raise ValueError('Expected a plain decimal in µm of magnitude at most 1,000,000.')
    return Decimal(s)


def measure(path,expected,tolerance):
    limit=number(tolerance)
    if not 1<=expected<=1000 or limit<=0:
        raise ValueError('Use a positive threshold and a count of 1–1,000 complete trials.')
    if not path.is_file() or path.is_symlink():
        raise ValueError('Use one regular local file.')
    with path.open('rb') as f:data=f.read(2_000_001)
    if len(data)>2_000_000:raise ValueError('File exceeds 2 MB.')
    reader=csv.reader(io.StringIO(data.decode('utf-8-sig'),newline=''),strict=True)
    if next(reader,[])!=HEADER:raise ValueError('Header differs from the positions example.')
    sessions=set();seen=set();trials={};coords=set();targets=set();warnings=[]
    for j,items in enumerate(reader,2):
        if len(items)!=len(HEADER):raise ValueError(f'Invalid or blank CSV row {j}.')
        r=dict(zip(HEADER,items))
        if not all(ID.fullmatch(r[k]) for k in ['instrument','session','grid','setting','trial','frame_id']):
            raise ValueError(f'Bad identifier on row {j}.')
        sessions.add((r['instrument'],r['session'],r['grid']))
        if len(sessions)!=1 or r['units']!='um':
            raise ValueError('Use one instrument, session and detector grid. Coordinates must be in um.')
        if r['quality']!='ok' or ROLES.get(r['role'])!=r['approach']:
            raise ValueError(f'Row {j} is flagged or has a wrong role or approach. Preserve failures.')
        trial=trials.setdefault((r['setting'],r['trial']),{})
        if r['frame_id'] in seen or r['role'] in trial:
            raise ValueError(f'Reused frame or role on row {j}.')
        seen.add(r['frame_id'])
        xy=(number(r['x']),number(r['y']));coords.add(xy)
        trial[r['role']]=xy
        if r['role']=='target':targets.add(xy)
    if len(trials)!=expected or len(seen)!=3*expected:
        raise ValueError('Planned trial count or triple incomplete. Check the entire log.')
    if len(coords)<len(seen):warnings.append('Repeated coordinates detected. Check rounding, duplicate exports and independence.')
    if len(targets)<expected:warnings.append('Repeated target positions. Check for a shared reference under different IDs.')
    with localcontext() as ctx:
        ctx.prec=96
        result=[]
        for (setting,key),t in sorted(trials.items()):
            x,y=t['target']
            a,b=((x-t[k][0])**2+(y-t[k][1])**2 for k in ('unchanged','returned'))
            result.append(dict(setting=setting,trial=key,before_um=a.sqrt(),after_um=b.sqrt(),
                               moved_closer=b<a,within_limit=b<=limit*limit))
        return dict(kind='Descriptive paired distances only',units='um',trials=expected,
                    before_um=mean(v['before_um'] for v in result),after_um=mean(v['after_um'] for v in result),
                    threshold_um=limit,within_limit=sum(v['within_limit'] for v in result),
                    moved_closer=sum(v['moved_closer'] for v in result),measurements=result,warnings=warnings,
                    interpretation='Check frame pairing, scale, independent targets and drift. No geometry or future performance inferred.')

"""Budgeted, conditional retrospective evidence replay. No instrument API."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_csv(p):
    with Path(p).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def flag(s):
    if str(s).lower() == 'true': return True
    if str(s).lower() == 'false': return False
    raise ValueError(f'Expected boolean, got {s!r}')


def finite(s):
    v = float(s)
    if not math.isfinite(v): raise ValueError('Nonfinite evidence')
    return v


def read_run(folder):
    folder = Path(folder)
    pp, mp, ap, am = [folder / n for n in ('request_plan.csv', 'request_manifest.json', 'retrospective_reveal.csv', 'reveal_manifest.json')]
    m, a = json.loads(mp.read_text()), json.loads(am.read_text())
    sha = digest(pp)
    if m.get('goal') != 'cu_with_relief' or m.get('frozen_plan_sha256') != sha or a.get('plan_sha256') != sha:
        raise ValueError('Expected a frozen joint brass plan and its matching reveal')
    if '31.45 nm' not in a.get('endpoint',''):
        raise ValueError('Unknown reveal endpoint; do not silently change its threshold')
    plan, audit = read_csv(pp), read_csv(ap)
    if len(plan) > int(m['requested_budget']): raise ValueError('Plan exceeds ROI budget')
    return plan, audit, {p.name: digest(p) for p in (pp,mp,ap,am)}


def validate(plan, audit):
    ids = [int(r['priority']) for r in plan]
    if ids != list(range(1, len(ids)+1)) or not ids:
        raise ValueError('Expected nonempty sequential unique priorities')
    keys = [int(r['priority']) for r in audit]
    if len(set(keys)) != len(keys) or set(keys) != set(ids):
        raise ValueError('Audit must have exactly one row for each frozen ROI')
    lookup = {int(r['priority']):r for r in audit}
    for r in plan:
        a = lookup[int(r['priority'])]
        if 'NO STAGE COMMAND' not in r.get('execution_status',''):
            raise ValueError('Unexpected execution status')
        if any(str(r[k]) != str(a[k]) for k in ('x_eds_pixel','y_eds_pixel','category')):
            raise ValueError('Audit ROI identity mismatch')
        cov = finite(a['common_coverage'])
        if not 0 <= cov <= 1 or flag(a['evaluable']) != (cov >= .8):
            raise ValueError('Inconsistent coverage gate')
        if flag(a['evaluable']):
            resolved = flag(a['chemistry_resolved'])
            assigned = finite(a['assigned_fraction'])
            if not 0 <= assigned <= 1 or resolved != (assigned >= .8):
                raise ValueError('Inconsistent chemistry gate')
            cu = finite(a['cu_higher_fraction_assigned']) if resolved else None
            if resolved and not 0 <= cu <= 1: raise ValueError('Invalid Cu fraction')
            h0, h1 = [finite(a[k]) for k in ('relief_saved_nm','relief_offset_nm')]
            if min(h0,h1)<0: raise ValueError('Negative height range')
            hits = [resolved and cu>=.5 and h>=31.45 for h in (h0,h1)]
            if [flag(a[k]) for k in ('joint_saved','joint_offset','joint_both')] != [*hits, all(hits)]:
                raise ValueError('Inconsistent retrospective joint endpoint')
    return lookup


def replay(plan, audit, *, credits=10, eds_cost=1, afm_cost=2, before=None, after=None):
    """Fixed ROI order; adapt only follow-up. Credits are illustrative, not seconds/dose."""
    if any(type(x) is not int or x<=0 for x in (credits,eds_cost,afm_cost)):
        raise ValueError('Costs and budget must be positive integers')
    evidence = validate(plan,audit)
    events=[]; results=[]; remaining=credits
    def emit(r, action, cost, result, detail):
        nonlocal remaining
        if cost>remaining: raise RuntimeError('Budget overrun')
        remaining-=cost
        e=dict(step=len(events)+1,priority=int(r['priority']),x_eds_pixel=int(r['x_eds_pixel']),y_eds_pixel=int(r['y_eds_pixel']),action=action,cost_credits=cost,remaining_credits=remaining,outcome=result,detail=detail)
        events.append(e)
        if after: after(e)
    for r in plan:
        p=int(r['priority']); a=evidence[p]
        def finish(status, followup):
            results.append(dict(priority=p,category=r['category'],x_eds_pixel=int(r['x_eds_pixel']),y_eds_pixel=int(r['y_eds_pixel']),status=status,next_human_action=followup))
        if remaining<eds_cost:
            finish('NOT VISITED — budget','Retain for a later review');continue
        if before: before(r,'EDS evidence query',eds_cost,remaining)
        if not flag(a['evaluable']):
            emit(r,'EDS replay query',eds_cost,'UNTESTED','Joint audit unavailable; chemistry alone was not independently audited here')
            finish('UNTESTED','Acquire or review local EDS; verify registration');continue
        if not flag(a['chemistry_resolved']):
            emit(r,'EDS replay query',eds_cost,'UNRESOLVED','Insufficient assigned chemical signal; no material label asserted')
            finish('CHEMISTRY UNRESOLVED','Review spectra, counting statistics and geometry; no automatic AFM follow-up');continue
        cu=finite(a['cu_higher_fraction_assigned'])
        if cu<.5:
            emit(r,'EDS replay query',eds_cost,'NOT SUPPORTED',f'Cu-higher fraction among assigned cells {cu:.3f}')
            finish('CHEMISTRY NOT SUPPORTED','Skip AFM for this request; retain other scientific uses');continue
        emit(r,'EDS replay query',eds_cost,'SUPPORTED SIGNAL',f'Cu-higher fraction among assigned cells {cu:.3f}; not concentration')
        if remaining<afm_cost:
            finish('AFM DEFERRED — budget','Verify alignment before targeted AFM');continue
        if before: before(r,'AFM evidence query (historical placements only)',afm_cost,remaining)
        h0,h1=[finite(a[k]) for k in ('relief_saved_nm','relief_offset_nm')]
        if min(h0,h1)>=31.45:
            outcome='JOINT HIT IN BOTH PREVIEWS'; follow='Independent registration and native AFM roughness measurement'
        elif max(h0,h1)>=31.45:
            outcome='REGISTRATION SENSITIVE';follow='Resolve alignment before interpreting or measuring roughness'
        else:
            outcome='RELIEF NOT SUPPORTED';follow='No joint target demonstrated at this scale'
        emit(r,'AFM replay query',afm_cost,outcome,f'Coarse height ranges: saved {h0:.2f} nm; offset {h1:.2f} nm; screen 31.45 nm')
        finish(outcome,follow)
    return events,results,dict(credits=credits,spent=credits-remaining,remaining=remaining,eds_queries=sum(e['action']=='EDS replay query' for e in events),afm_queries=sum(e['action']=='AFM replay query' for e in events),joint_hits_both=sum(r['status']=='JOINT HIT IN BOTH PREVIEWS' for r in results),registration_sensitive=sum(r['status']=='REGISTRATION SENSITIVE' for r in results))

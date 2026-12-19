#!/usr/bin/env python3
"""Bound deflector height for the manufactured uniform-aperture model only."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from offline.linear import ALPHA, F, K, S, U, ZLO, f, guard, need
from offline.records import read_json


def assess(case):
    required={'model','assumptions_verified','gain_bounds','estimate_mm','views','origin','units',
              'fixed_transfer_and_direction','bounded_error_includes_systematics'}
    need(type(case) is dict and set(case) in (required,required|{'monitor'}),'Unexpected or missing fields.')
    need(case['origin']=='manufactured' and case['model']=='manufactured-linear-v1',
         'Only the manufactured uniform-source linear model is supported.')
    need(case['units']=='um_observation_mm_height','Use µm observations and mm heights.')
    need(case['assumptions_verified'] is True and case['fixed_transfer_and_direction'] is True
         and case['bounded_error_includes_systematics'] is True,
         'Transfer, direction and total error bounds must be established independently.')
    need(type(case['gain_bounds']) is list and len(case['gain_bounds'])==2,'Supply [gain_min, gain_max].')
    need(type(case['views']) is list and 1<=len(case['views'])<=4,'Use one to four views.')
    fields={'slot','supported','x_um','y_um','bound_um','rms_um','rms_bound_um','fraction','fraction_bound'}
    for view in case['views']:
        need(type(view) is dict and set(view)==fields,'Unexpected or missing view fields.')
    if 'monitor' in case:
        v=case['monitor']
        need(type(v) is dict and set(v)=={'kind','registered_on_minus_off','unselected_beam',
                                         'clear_radius_mm','difference_um','bound_um'},'Invalid monitor declaration.')
        need(v['registered_on_minus_off'] is True and v['unselected_beam'] is True,
             'The monitor must cover the unselected beam and independently registered on-minus-off difference.')
        need(f(v['clear_radius_mm']) >= (U-S)*ALPHA+K*F('1.25')*(U-ZLO),'Monitor support may truncate the footprint.')
    result=guard(case)
    result['status']='conditional_bound' if result['tolerance'][0]['chosen_estimate_supported'] else 'withhold_at_0.2_mm'
    result['explanation']='Bounded-error illustration only. No RC1 classification or equipment decision.'
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('record',type=Path)
    a=p.parse_args()
    need(a.record.is_file() and a.record.stat().st_size<=65536,'Expected a small local record.')
    print(json.dumps(assess(read_json(a.record,parse_float=str)),indent=2,allow_nan=False))


if __name__=='__main__':
    os.umask(0o077)
    try:main()
    except (ArithmeticError,ValueError,KeyError,TypeError,AttributeError,OSError,RecursionError) as exc:
        print('Bound withheld.',str(exc),file=sys.stderr)
        sys.exit(2)

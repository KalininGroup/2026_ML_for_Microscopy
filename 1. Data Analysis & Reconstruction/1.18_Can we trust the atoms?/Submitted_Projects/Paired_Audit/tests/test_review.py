"""Checks on the display-only peak map, exports and independent endpoints."""
from pathlib import Path
import numpy as np
import pytest
import json
import bootstrap_paths
from tools.window import smaller_maxima
from tools.predictions import tables
from tools.workflow import plan
from supplement.contrast import transition, collate

ROOT = Path(__file__).resolve().parents[1]


def test_dense_pair_and_far_pair():
    im = np.zeros((13, 13))
    im[5, 5], im[5, 8], im[5, 2] = 100, 60, 25
    # Lo and hi come from a longer top plateau in the corner, so 25 is exactly excluded.
    im[11, 0:4] = 100
    mask = smaller_maxima(im)
    assert np.argwhere(mask).tolist() == [[5, 8]]
    assert np.array_equal(mask, smaller_maxima(im * 1.5 + 81))
    im[5, 8] = 0
    im[5, 10] = 60
    assert not smaller_maxima(im).any()


def test_plateau_is_a_grid_and_edges_reflect():
    im = np.zeros((11, 11))
    im[0, :2] = .8
    im[0, 4], im[-1, -1] = 1, 1
    assert np.argwhere(smaller_maxima(im)).tolist() == [[0, 0], [0, 1]]
    assert not smaller_maxima(np.ones_like(im)).any()
    assert not smaller_maxima(np.array([[.25]])).any()
    with pytest.raises(ValueError):
        smaller_maxima([[np.nan]])


def test_reference_intersection_excludes_unmatched_and_reassignment():
    v = collate(4, np.array([3, -1, 1]), np.array([.5, np.nan, .1]))
    assert np.isnan(v[[0,2]]).all() and v[3] == .5 and v[1] == .1
    with pytest.raises(AssertionError):
        collate(4, np.array([2, 2]), np.array([.5, .3]))


def test_f1_tie_and_direction():
    x = dict(tp=4,fp=2,fn=0)
    assert transition(x, dict(tp=8,fp=1,fn=3)) == 'same'
    assert transition(x, dict(tp=4,fp=1,fn=0)) == 'up'
    assert transition(x, dict(tp=3,fp=2,fn=1)) == 'down'


def test_explicit_closed_world_for_exports():
    items = list(tables(ROOT))
    assert len(items) == 23
    assert {s for s,a,p,h in items if a=='gaussian'} == {'experimental','test','wei'}
    assert all(len(h)==64 and p.is_dir() for _,_,p,h in items)
    commands = list(plan(Path('reproduction/synthetic'), with_wei=True, prepared=Path('data')))
    assert sum(cmd[:2] == ['reproduce.py','pilot'] for cmd in commands) == 1
    assert sum('supplement.contrast' in cmd for cmd in commands) == 3
    assert not any('prepare' in cmd for cmd in commands)


def test_reported_budget_ceiling_and_floor():
    read=lambda stage: json.loads((ROOT/'results'/stage/'analysis.json').read_text(encoding='utf-8'))
    data = read('test')
    q = data['methods']['pixelflow']['points_90']
    total = q['flagged_unmatched'] + q['retained_unmatched']
    assert total == data['all']['fp'] == 86737
    assert round(100 * (q['total']//10) / total,2) == 39.97
    assert round(100 * q['flagged_unmatched'] / total,2) == 39.11
    wei = read('wei')
    floor = max(0, 47 - (wei['images'] - wei['failed_images']))
    assert floor == 28
    assert {k:m['at_50']['failures'] for k,m in wei['methods'].items()} == {
        'confidence':28,'stability':28,'confidence_fit':42,'patch':28,'pixelflow':28}

"""Petar's stacks as the plan: frame counts and steps match the sets he uploaded. Needs the MLM3 checkout only for the import."""
import numpy as np
import pytest

from acquisition import stacks

WD0 = 5.8238986e-3        # S2-a seed 3, as in reconstruction/prelim_data/S2-a_seed3_step2.79um/acq_extra.json


@pytest.mark.parametrize("task,n,step_um", [("S2-a", 6, 2.7866), ("S2-b", 11, 1.0), ("S2-c", 9, 10.0), ("S2-d", 22, 3.9)])
def test_frame_count_and_step_match_petars_sets(task, n, step_um):
    wds = stacks.petar_wds_mm(task, WD0)
    assert len(wds) == n
    assert np.allclose(np.diff(wds) * 1e3, step_um, atol=1e-6)       # highest point first, WD grows by one step
    assert wds == sorted(wds)


def test_s2a_matches_the_working_distances_in_his_meta():
    wds = stacks.petar_wds_mm("S2-a", WD0)
    assert abs(wds[0] - 5.811898622760176) < 1e-6 and abs(wds[-1] - 5.825831804522871) < 1e-6

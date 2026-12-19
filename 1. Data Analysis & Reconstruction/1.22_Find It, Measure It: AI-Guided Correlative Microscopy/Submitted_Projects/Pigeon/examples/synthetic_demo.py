"""Small, deterministic planning example. All signals and coordinates are artificial."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afmflow.request_planner import plan, reveal_plan
from afmflow.adaptive_replay import replay
from report_eds_evidence import summarize


def demo():
    # A smooth score field, with an out-of-range corner reserved for exploration.
    y, x = np.indices((40, 40))
    survey = dict(survey_oof_score=(x + 10) / 50, survey_fold=np.zeros_like(x),
                  survey_coverage=(x >= 4) & (x < 37) & (y >= 4) & (y < 37), bsd_height_std=(y + 1) / 40,
                  survey_outside_train_range=(x >= 32) & (y >= 20))
    frozen = plan(survey, budget=5, exploration=2)["plan"]
    # Only now supply simulated chemical labels and two height scenarios.
    axes = dict(x_pixel=np.arange(40), y_pixel=np.arange(40),
                x_stage_sem_frame=np.arange(40.), y_stage_sem_frame=np.arange(40.))
    eds = dict(labels=(x >= 15).astype(int), valid_mask=np.ones_like(x, bool),
               low_yield_mask=(x >= 32))
    common = x >= 24
    saved = dict(**axes, height=0.003 * y, valid=common, coverage=common.astype(float))
    alternate = dict(saved, height=0.012 * y)
    joint = reveal_plan(frozen, {**survey, **eds, **axes}, saved, alternate)
    _, outcomes, stats = replay(frozen.to_dict("records"), joint.to_dict("records"))
    print("SYNTHETIC EXAMPLE | No experimental data or instrument access")
    print("ROI  (x, y)    role                     EDS alone                     joint replay")
    for roi, outcome in zip(frozen.itertuples(), outcomes):
        xy = (roi.x_eds_pixel, roi.y_eds_pixel)
        evidence = summarize(eds, *xy, roi.radius_pixels)
        print(f"{roi.priority:>3}  {str(xy):<9} {roi.category:<24} {evidence['eds_status']:<29} {outcome['status']}")
    print(f"Illustrative credits spent: {stats['spent']} of {stats['credits']}")
    print("UNTESTED indicates missing common evidence. These artificial heights illustrate a threshold crossing.")


if __name__ == "__main__":
    demo()

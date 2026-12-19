"""Synthetic case generators from studies/, re-exported for tests without code duplication.

There is only one version.
"""

from case_anomalies import regions, residual
from case_classes import CASES, decide, generate
from case_eds_dwell import synthetic_blocks, binomial_em, matched_fixed, log_weights, sequential
from case_integration import cosine, inputs, errors, fc, surface
from case_planner import fixed_policy, greedy, world, run_policy
from case_relief import rules, scratches, block_rms, afm_noise

# WP2 execution record

**Post-submission, unpublished.** See wp2/decisions.csv, wp2/summary.csv and wp2/scores.csv. The pilot used only validation masks 500, one per training family. Pilot timings and projection are in wp2_pilot.log. The full run reused the WP1 plans for 60 layouts.

The expected squared-error gradient averages eight shared training-distribution draws (seed 2028). The learning rate is 0.95 divided by the mean squared process gain. Projection matches the selected network dose after each step. Exposure 2.0 and 200 iterations came from WP1. The robust planner never sees evaluation draws. Seed 2027 generates joint evaluation conditions, choosing each gain interval with equal probability. All 33 settings are in wp2/conditions.csv and identical between pilot and full execution.

The primary contrast weights the 24 out-of-range conditions equally. The public condition is excluded. No thresholds, shifts or plans changed after inspection. The claimed advantage over the original nominal Physics 35 in the public condition does not establish superiority over matched robust physics, even in that condition. These synthetic tests do not establish physical robustness.

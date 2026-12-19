# 3.18 · AtomFab fabrication policy

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L865-L879) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Lovro](../../team/LOVRO.md) · P0 · medium effort · Preliminary

Construct a chosen silicon pattern in simulated graphene reliably with low exposure and damage.

[Solutions](../../tasks/3.18/solutions) · [Results](../../tasks/3.18/results) · [Research](../../tasks/3.18/research) · [Lovro](../../tasks/3.18/solutions/lovro) · [gyms-data notes](../../shared/gyms-data/BASELINE.md)

**Local evidence** · Lovro’s fenced hexagon 176/200 vs graph planner 166/200 and greedy 136/200 on paired simulations

Lovro reports 190/200 trimer and 189/200 hexagon completions. His planner learns a rejection rate and ignores the reward, so clarify how it satisfies the reinforcement learning requirement. A separate local exposure policy trailed the planner 41/48 to 43/48. Synthetic placement score rose from 0.814 to 0.853 over 24 targets. The candidate spent 0.239 more dose units per episode and slightly increased damage. Independent local replay (synthetic diagnostic). Belief planning gained 0.0032 against balanced planning. The result remains inconclusive. Independent synthetic check. The planning change lost 143 completions against balanced planning despite 34 fewer damage events. Independent synthetic check. Switching gained 107 faulty completions against balanced planning but lost 26 clean completions. Against belief it lost 18 faulty completions. Independent synthetic check. The threshold gained 118 faulty completions and lost 40 clean ones against balanced. Six of nine targets lost clean yield after matching exposure. Independent synthetic replay. Faulty completion improved after dose matching. Clean completion declined and the overall raw difference interval included zero. The synthetic replay gained 70 completions in 31,536 trials against balanced. Exposure and damage increased. Committing once gained four synthetic completions versus belief at the cost of 47 more damage events. Clean completion fell against balanced.

Last review [20](../../archive/swarm/karla-reports/reviews/20.md) · negative.

## Scoring

Compare exact target completion, occupancy, damage, beam exposure and actions on paired trials. The brief leaves the target to the team.

## Data and access

AtomFab Gym and the starter notebook use simulated structures. Lovro’s branch contains separate archives for each target.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-18) · [Submission checklist](../../SUBMISSION.md)

Check the target and seed in Lovro’s t3.18 README and executed notebooks. For the main branch compare p8_atom.py rows at seed 845319 in swarm/results.jsonl. Keep these 16 trials separate from Lovro’s 200.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.18 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Compare exposure and damage on identical paired targets.
2. Separate the contribution of the learned rejection rate from planning alone.
3. Check whether a reward-trained agent improves on the planner under the same interaction cap.

## Delivery requirements

Package a policy, executed notebook, target design and comparisons of rewards, reliability and cost. Clarify the role of learning.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->

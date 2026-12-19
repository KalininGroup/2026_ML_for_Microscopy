# Design review and corrections

Codex and Claude Fable 5.2 drafted separate designs before seeing each other's proposal. Both used the task brief, earlier failures and grouped comparisons, pinned source, original probe study and calibration audit. We provided the same relevant evidence, including inventories of larger files. The coverage differed. Claude reviewed the pasted materials, study indexes, one trajectory header and simulator rules during design. A large inventory read failed and it read an excerpt instead. Its cross-review used the supplied text and proposals. It did not execute code or independently check all rows, images or calibration files. Codex implemented and ran the study.

Both requests specified claude-fable-5-2 with xhigh effort. The two responses and usage records identified that model. The client did not report effective effort. The local lock records the chosen protocol after the exchange. This review supplies design criticism, not empirical validation.

## Decisions before scoring

* A proposed translating a cube without changing its size, keeping the expert setting and physical starts fixed. That comparison retains edge starts. It exposes a dependence on clearance for movement. Edge starts alone can favour one policy.
* B proposed moving one wall and using only starts at least one step inside. This ensures both initial focus probes are supported. It changes width as well as position. The whole recorded cube provides a counterfactual for any newly forbidden move.
* B's cross-review challenged both original baselines. We accepted the criticism and selected a search among 12 candidates inside each training split. We chose the one-wall comparison for the primary test. The equal-width translation is secondary. Both use a fixed hybrid. The comparisons answer a question about this candidate, not the best achievable performance of two independently tuned controller families.
* We retained two mirror training-weight checks. A change after reweighting can reveal sensitivity to the training distribution. It does not by itself prove a shortcut.

## Checking the geometric arguments

1. B correctly identified a forced failure for plain unit search. It tries both signs around the same pivot on each axis in the first sweep. Earlier moves on other axes cannot move it off the relevant face. The 25-image cap covers that first sweep. The hybrid may move off a face before its first sweep. This distinction motivates the interior-start primary comparison.
2. On the one-wall test a controller that knows its relative bounds can identify the short axis. It still cannot tell which side moved. For a width-7 source with h=3, the two candidate physical intervals are [−1,3] and [−3,1]. An observed start two steps from each end gives relative limits [−2,2] in either case. The target lies either one step left or one step right. For every allowable relative interior start the same two-way ambiguity holds. The bound is 50% when the two signs are balanced. Revealing the sign as well would allow 100%. The archived blind policy uses no sign. We check the count on every volume.

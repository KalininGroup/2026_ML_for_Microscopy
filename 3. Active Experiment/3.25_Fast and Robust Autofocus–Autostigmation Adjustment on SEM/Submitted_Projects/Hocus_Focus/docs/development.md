# Comparing closed-loop AFAS controllers

The primary question is how often each controller reaches the exact optimum
within a fixed move budget. Compare several budgets to measure how quickly
success improves. A controller that stops immediately can look efficient
while failing most starts.

1. **Audit the data.** Check grid completeness, axis signs, specimen IDs and
   magnifications. Freeze group assignments before creating crops or pairs.
   If specimen IDs cannot be verified, label the holdout by the grouping
   actually used. Check whether specimen and magnification vary independently.
2. **Establish references.** Once implementation begins, verify that stopping
   at the optimum succeeds and stopping one step away fails. Run upstream
   baselines under their documented acquisition limits. Record the simulator
   revision, dataset digest, split, starts, seeds, boundary mode and budgets.
3. **Test candidate methods.** Classical search, physics-based estimates,
   learned policies and hybrids can share the same evaluator. Tune only on
   development groups. Give each method its own module and small fixture.
4. **Compare on frozen starts.** Report exact success, wrong stops, exits,
   mean moves, delivered images and final distance across all episodes.
   Break results down by specimen and magnification. Keep native acquisition
   counts distinct from workbench move counts.

## Optional experiment with consecutive frames

Compare a single-frame controller, a controller that takes a dedicated probe
and one that reuses the previous image. Match starting points and budgets,
count probe moves and include a matched-cost random probe. If a model predicts
from the pair midpoint, convert its correction to the current position.

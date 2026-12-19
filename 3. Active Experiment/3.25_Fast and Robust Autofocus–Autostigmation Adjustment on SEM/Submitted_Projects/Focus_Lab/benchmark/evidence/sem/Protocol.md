# Paired SEM range experiment

Private offline experiment for challenge 3.25, 15 December 2026 in Erlangen before launch. No command is sent to any real microscope. This implements the nested-range comparison from the earlier Codex and Claude review in the local eight-field audit. It uses no 1.18 inputs.

## First decision

Does the advantage of retry over memory change when the same recorded field has narrower limits? Average over fields the change in the percentage of explicit correct stops, retry minus memory on the 7³ range less retry minus memory on the 9³ range. Declare a practically large range effect only if this mean reaches 2.28 percentage points and is positive in at least six of eight fields. A smaller or inconsistent difference weakens this particular explanation for the earlier cross-field gap. No claim about the contribution of a specimen variable follows from a negative result.

## Separate policy decision

Prefer immediate reversal to retry only if it improves the mean correct-stop rate and wins at least six of eight fields in both ranges, without raising either the mean wrong-stop rate or mean request count in either range. Report correct stops, wrong stops, timeouts, final-position hits whether or not explicitly stopped, mean requests, and sensitivity to omitting each acquisition date. Show memory and full feedback alongside both. Full feedback alone uses actual movement history and target readback. Memory avoids known blocked requests and uses the next admissible policy action. Retry repeats one blocked request first. Immediate reversal counters a blocked request directly. Use the same previously inspected control implementation for all four.

## Units and selection

The unit is one volume, not one starting point. Use the public dataset metadata only to select eight 9³ fields outside the eight previous fields and the development field 08. Within each date, sort by SHA-256 of the UTF-8 string range325-v1/ followed by the field ID. Order the available fields by rank within date and then date in ascending order. Take the first eight. This gives each date a turn before selecting a second field from any date. Record the IDs, code and environment before scoring. The published actor trained on all 40 fields. These fields are new to this controller audit, not held out from actor training. Dates need not correspond to distinct specimens.

Use every integer start from −3 to +3 on each axis (343 starts). Pair each start with itself across both limits. Keep images, native steps, observation settings, pretrained plain47 actor and 24-command budget fixed. Use actual image lookup only. Apply hard clipping at ±3 or ±4 in grid coordinates. A blocked request still consumes a command. No synthetic exterior images. No access to absolute coordinates or ground truth by the policy. Only the evaluator can inspect the hidden starting position and final offset. Record explicit stop only if the selected action is STOP at the reference. Reaching the reference at timeout counts as a final-position hit only. No injected missed steps here.

Before opening the selected fields, require that all central starts on the old volume 16 at full range reproduce the previous four outcomes, final offsets, stop reasons and command counts. Retain all outcomes. Check positions by independent integer replay and compare policy decisions with the same actor using a separate implementation. Report sensitivity to acquisition date. No replacement volumes or parameter changes based on outcomes.

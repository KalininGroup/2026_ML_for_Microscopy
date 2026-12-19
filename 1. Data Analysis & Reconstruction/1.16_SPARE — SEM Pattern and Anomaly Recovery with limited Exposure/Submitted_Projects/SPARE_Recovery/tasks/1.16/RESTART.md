# Task 1.16 · Recover low-exposure SEM patterns and defects

Approved worker brief. Run on Karla with personal Codex, Astra 6.2 High Fast. Pattern 2 is primary. Pattern 1 is secondary. Frane handles team portal uploads.

## Starting point and data

Locate Frane’s latest solver, including his Pattern 2 changes, in the team’s authorized handoff or repository. Record the base commit or archive checksum and its run command. Extend that version in a separate working copy. The audited checkout has a Pattern 1 implementation; its relationship to Frane’s latest work and to submission 25 needs confirmation.

Use only SPARE organizer data. Stage the authorized team Frame Library exports for both patterns, the textured practice archive and associated manifests on Karla. Inventory fields, dimensions, voltages and numbered frame slots. The last audit verified the public starter and sample package. The private exports and latest Pattern 2 solver have no confirmed Karla path. On launch, check existing authorized locations first. If an item remains missing, report exactly which artifact is needed and which work can proceed. Keep the task open for recovery.

## Pattern 2 first

Reconstruct the textured film and recover defect locations and shapes using as few of the 17 available 1 kV frames per field as the evidence supports. Start by reproducing the current solver on real inputs. Compare its extension against a raw single frame, a simple average, and the unchanged solver. Match field, crop, grayscale display and declared inputs when comparing methods. Compare frame counts separately so the value of an additional exposure is visible.

For each run, declare the exact slots actually used, including frames used for selection, alignment or calibration and any discarded afterward. The organizer allows at most eight frames per field. For a disjoint-subset check, run the frozen method separately on each subset and report each declaration. Judge whether location and shape recur. Distinguish reproducibility from correctness against a hidden annotation. Record ambiguous detections and false-alarm risks. The Pattern 2 portal scores every valid completed submission and uses an eight-pixel detection matching radius. [Pattern 2 rules](https://challenge.aiscia.com/microscopy-hackathon-2/pattern-2/rules)

## Pattern 1 second

Replay the team’s one-frame 500 V method. Its recorded official score is 95.41/100, submission 25. Preserve that version. Test whether changes improve defect shape or reconstruction at the same exposure. If extra frames help, show the exposure tradeoff. The organizer releases six 500 V and five 1 kV frames per field with the same eight-frame combined maximum. Qualification requires image structural similarity of at least 0.88 and pooled defect F1 of at least 0.80 with a four-pixel matching radius. [Pattern 1 rules](https://challenge.aiscia.com/microscopy-hackathon-2/rules)

## First private review

Show one real Pattern 2 crop on a common scale as a raw frame, a simple average, Frane’s baseline and the extension. List exact slots and exposure for each. Show one convincing defect and one ambiguous detection or likely false alarm. Include input evidence, marked locations, recovered shapes, and the result from a disjoint frame subset where available. Explain where drift, weak contrast or noise changes the decision. Disclose missing examples or reference labels.

## Verification and delivery

Worker and reviewer load be-delusional and use Hillclimb. Target the largest observed failure on real inputs, compare against the pinned baseline at matched exposure and use hillclimb verify with a runnable local check. Independently replay frozen outputs on unused fields or subsets where available. Report local proxies and official scores separately. Prior synthetic targets and historical compute caps belong to earlier runs.

Deliver reproducible source with run.py at the ZIP root, dependencies, exact frame declarations, replay commands and an example prediction ZIP. Each field needs a float32 reconstruction and defect points in [x, y] coordinates, with frame counts by voltage in submission.json. Give Frane a candidate tied to a specific code commit and frame declaration. Record official submission IDs by pattern when Frane supplies them. The portal deadline is 18 December at 05:59 Zagreb time. [Final submission instructions](https://challenge.aiscia.com/microscopy-hackathon-2/final-submission)

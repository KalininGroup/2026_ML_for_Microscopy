# Video script, problem 1.4 (about 2 minutes, 324 words)

Pages to record from: `/pitch/` (six full-screen slides) or `/present/` (one scrolling page with the words).
Organisers ask for a '~2-minute video about the project' (agenda page, read 17 Dec 2026). You record and upload; nothing here is sent anywhere.

## Slide 1 (0:00 to 0:15): What are these molecules, and how sure are you?

On screen: 13 unknown molecules from a meteorite, imaged by atomic force microscopy with a carbon monoxide tip.

Say: "These are single molecules from a meteorite, photographed with a microscope whose tip ends in one carbon monoxide molecule. The problem asks: what are they, and how sure are you?"

## Slide 2 (0:15 to 0:35): Guess and check, 192 times

On screen: A library of 192 candidates, each simulated with the probe-particle model, ranked by how well the pictures match.

Say: "Our team guesses and checks. We simulate what each of 192 candidate molecules would look like, and rank them by how well the simulated pictures match the measured ones across a stack of tip heights."

## Slide 3 (0:35 to 0:55): Right 86 % of the time, and we know which 14 % fail

On screen: n = 384 simulated stacks, interval 82 to 90. Six splits: at most 2.3 points lost. Errors are look-alikes in the library: 100 % down to 61 %.

Say: "On 384 simulated image stacks the top pick is right 86 percent of the time. Holding out whole ring systems costs two points at most, so it is not memorising. The errors have one cause: a look-alike in the library. Molecules with no close look-alike are right every time; the most confusable quarter, 61 percent. It gets the ring core right and the side group wrong."

## Slide 4 (0:55 to 1:20): Confidence you can check, with one condition

On screen: Stated 90 %+ is right 98 %. But with the true molecule removed it barely notices (AUROC 0.66), and only 10 of 19 families are reported in meteorites.

Say: "The confidence is calibrated: when it says ninety percent or more, it is right ninety-eight percent of the time. But remove the true molecule from the library and it barely notices. So confidence depends on whether the answer is on the list, and a literature search through Valency finds only ten of our nineteen molecule families ever reported with meteorites."

## Slide 5 (1:20 to 1:42): On real images: right once in three. We found why, fixed it: three in three

On screen: Three measured sets of known molecules. The failing one had a model bent by 1.5 angstrom; flattened, it ranks first. Unknowns still match worse than any simulated case.

Say: "Then the real test. On three measured sets of known molecules, it was right once. We looked at why: the library's model of the failing molecule was bent by one and a half angstroms, where the real one lies flat. We flattened it and re-ran. Now it is right three times in three, by a wide margin. No unknown shows even half that margin, so none is identified yet."

## Slide 6 (1:42 to 2:00): What we claim, and what we do not

On screen: A reproducible workflow, measured confidence, a corrected library, and one unknown whose answer does not move. No identification yet.

Say: "So here is what we claim: a reproducible workflow, confidence we actually measured, and one row per unknown saying what is decided. When we flattened every bent model, ten of thirteen answers changed. One did not: field seven, a perylene-like core, which also wins from either half of its scans. That is our lead, not yet an identification. Everything is open in our repository."

## If the team wants only a 30-second evaluation segment

Use slides 3 to 5 trimmed to: "On simulated images the top pick is right 86 percent of the time, and harder splits cost two points at most. Stated ninety percent confidence comes true. On three measured image sets of known molecules it was right once; we traced that to a bent model in the library, flattened it, and it is now right three times in three."

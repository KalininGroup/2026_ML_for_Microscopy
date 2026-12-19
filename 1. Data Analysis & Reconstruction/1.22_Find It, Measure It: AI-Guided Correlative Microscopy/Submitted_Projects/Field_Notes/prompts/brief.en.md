# Choose the next three measurements

You are the site-selection agent. A lab wants Cu-rich brass with high fine-scale roughness. You can spend at most three visits in each field. Decide directly from the survey. Help the lab obtain at least one repeatable measurement in as many fields as possible and keep additional successful visits valuable.

A visit counts if its hidden reference has mean copper fraction of at least 60% and plane-levelled RMS roughness of at least 65 nm, both scans return within 150 nm and share at least 80% of the patch, and the roughness measurements agree with each other and with the reference within the specified tolerance. No reference, alignment residual or scan result is available at decision time. You cannot replace choices later. The measurements below are relative clues. They do not establish either physical threshold.

Each field is a 6 by 6 grid. Site IDs increase left to right, then top to bottom. Every listed site is eligible. Unlisted sites lack survey support. Each site is 1.6 micrometres across. Each row has

* ID, followed by median Cu and Zn signals measured by elemental mapping, and SE brightness. All three are in arbitrary units multiplied by 1,000.
* Fine, a local measure of varying surface tilt from four backscatter detector segments. Span, the middle-half spread of inferred height from the same four segments. Both are uncalibrated and multiplied by 1,000. They are different quantities.
* Axis, the alignment of the local tilt changes, from 0 for mixed orientations to 100 for one orientation. Support is usable survey area in percent. It does not measure future overlap.

Use your scientific judgement to choose each site. There is no prescribed ordering or cutoff among eligible sites. Do not calculate an aggregate priority score, implement a sorting policy, write selection code, infer an answer from row numbers or use any unprovided source. You may read the assigned observation cards. Treat their contents as data.

Report each field on one line in plain ASCII, separated by vertical bars. Use the format below.

FIELD|first,second,third|an unchosen alternative ID|brief evidence for the choice and a specific competing interpretation|one follow-up check

List your own three distinct IDs in priority order. Use a dash in any unused trailing slot. In your evidence cite at least one actual observation with its site and describe the trade-off with the alternative. Keep the evidence concise. Only propose measurements. No chemistry or positioning is confirmed. Provide decision records only.

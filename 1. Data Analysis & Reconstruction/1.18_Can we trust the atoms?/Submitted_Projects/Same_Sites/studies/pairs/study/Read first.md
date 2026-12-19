# How to read the test

Imagine a researcher measures one atomic-column spacing in two versions of an image. If the two values differ by 1.2 pixels, at least one must differ from the true distance by 0.6 pixels or more. The triangle inequality proves this. It does not say which reading is better.

In the first comparison the operator checks spacings which shorten by at least half a pixel. Every competing method gets the same number of checks in each field. We ask how often the check finds a real pair whose agreement with the annotations got worse. The second comparison searches for measurements that disappear after filtering.

The practical safeguard is simple. Keep the unfiltered observations. If two candidate columns now compete for a single peak, inspect the two endpoints before accepting a spacing. Two detections can also move together or share a bias. A lack of warnings gives no guarantee.

Read the two designs and critiques in reviews/. The protocol records the thresholds and disqualifying conditions chosen before running this new comparison. The same images were used in earlier experiments. Keep the comparison separate from blind validation.

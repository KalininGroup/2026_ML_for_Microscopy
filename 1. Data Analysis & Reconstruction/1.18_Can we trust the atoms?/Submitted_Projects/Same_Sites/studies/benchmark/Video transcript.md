# Same Sites · On-screen text

## 00:00  ·  Can a detection pass hide a missing distance?

Compare the same field before and after smoothing. Which distances can we still measure?

## 00:09  ·  We compare two lists of detected peaks.

We use the same peak finder twice. The warning uses only detected coordinates.

## 00:18  ·  Six missing matches affect seven distances.

A site can support several measurements. We need the reference annotations to count the exact losses.

## 00:28  ·  Positions improve on the sites both methods find.

The improvement survives a comparison on exactly the same sites. Detection F1 still falls from 0.944 to 0.927.

## 00:38  ·  Count the losses and gains separately.

Both endpoints have to match for a spacing to count. The net drop of 27 hides 32 individual losses.

## 00:48  ·  Why did 28 raw matches disappear?

Cropping the image edges cannot recover these missing interior matches.

## 00:58  ·  Which raw peaks deserve a second look?

Two simpler disagreement checks select the very same 32 peaks. There is no evidence that four pixels is superior.

## 01:08  ·  A warning can point to a false raw detection.

A warning rules out a shared match under the scoring tolerance. It cannot certify that the raw detection was real.

## 01:17  ·  Fewer accepted failures at a fixed budget

Agreement improves on starter confidence. The simple difference in peak counts retains two more passing images.

## 01:27  ·  The warning becomes noisy on simulated images.

All ten experimental frames pass F1. They cannot establish whether confidence finds failing experimental images.

## 01:37  ·  Use the warning to inspect a measurement.

Before accepting an enhanced image, inspect the sites your measurement depends on. A better average can hide a local loss.

## 01:47  ·  What the evidence supports

Private analysis dated 15 December 2026. Codex implemented the analysis and Claude reviewed the design and results.

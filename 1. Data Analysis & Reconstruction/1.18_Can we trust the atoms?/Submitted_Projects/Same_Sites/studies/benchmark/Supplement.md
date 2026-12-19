# Additional checks on saved detections

This supplement adds a learned detector and a matching audit to the original 1.18 demo. The video and PDF cover the earlier experiment only. Begin at Inspect.html. Use Reveal annotations on frame 03. Compare frames 04 and 06. Then open [the learned-detector viewer](study/Open.html) and inspect Wei 0022. The two datasets have different image IDs and different annotations.

The ParticleLocSeg comparison retains 47 reference spacings on the raw starter output for frame 03. Seven are unavailable after smoothing. The reference overlay is for evaluation. At inference the four-pixel warning uses predictions alone. It can flag false peaks and miss losses.

On Wei, the U-Net found 824 measurable pairs in field 0022 before smoothing and 801 afterwards. Its smoothed F1 was 0.947. In the [separate assignment audit](Spacing%20check/Assignment-audit/README.md), every one of the 23 lost spacings lacked a candidate at one endpoint within two pixels. The finding is relative to the reference annotations. It does not imply destruction of physical atoms.

The [executed notebook](study/Learned.ipynb) and [protocol](study/Protocol.md) report results on all fields. The learned warning failed to demonstrate a benefit over the controls. Both controls and the learned ranker retained all 36 useful Wei fields at the 71-field budget. We could not train the site model under the frozen rule.

Use [the compact replay](Spacing%20check/README.md) to reproduce the additional assignment check. The original, pre-launch study remains dated. The supplementary matching audit followed scoring on the same data. The viewer corrections and integration took place after launch. Codex prepared these changes. Claude's earlier review did not cover the new matching audit or this package integration.

# MembraneTrust AI — Suggested 4-minute pitch

Adjust the length to the organizers' actual time limit. Add your team member names before presenting.

**Slide 1 — Problem (25 seconds)**
Our project asks a simple question: can we trust a high segmentation score when what we really care about is a local membrane interruption? We built MembraneTrust AI for the TileBac challenge to measure candidate gaps and help scientists decide which regions to inspect.

**Slide 2 — Why Dice is not enough (30 seconds)**
We compared two pretrained models. The raw YOLO outer membrane mask is ring-like, while the reference is an enclosed region. Harmonizing those representations increases mean test Dice from 0.109 to 0.913. But that does not mean biological damage detection improved. We therefore keep the original mask separate from the reconstructed geometry.

**Slide 3 — Method (35 seconds)**
U-Net gives us an expected contour. Instead of asking only whether a predicted pixel is within a distance threshold of a contour point, we assign nearby original YOLO pixels to contour bins. We measure unsupported arcs, and use local image evidence and tolerance sensitivity to prioritize review. The projection reduces the tendency of a distance threshold to bridge gap endpoints.

**Slide 4 — Validation (40 seconds)**
We introduced controlled mask omissions at selected supported locations. Across 153 paired test experiments on 17 eligible predicted cells, arc projection achieved an F1 of 0.980 and reduced mean absolute gap-length error from 15.27 to 2.30 pixels, an 84.94% reduction relative to our baseline. The development result was similar. These are synthetic omissions, not expert-confirmed biological breaks.

**Slide 5 — Real-image output (30 seconds)**
Our maps show expected inner and outer boundaries, unsupported regions and local envelope-width variation. On the eligible test subset we identified 37 outer membrane candidates and ranked them for expert review. These are suspicious model-support regions rather than diagnoses.

**Slide 6 — Image evidence (35 seconds)**
We independently modified image contrast and segmentation masks. The mean image-evidence score fell by 65.7% under simulated local contrast loss. All eight mask-only omissions were flagged as possible omissions, whereas combined cases were marked ambiguous or for review. Under the tested global perturbations the worst absolute support change was 3.54 percentage points with the expected contour fixed.

**Slide 7 — Conclusion and demo (40 seconds)**
Our prototype provides quantitative, uncertainty-aware measurements without retraining segmentation models. In the live notebook, choose a test cell and show the original image, supported and unsupported arcs, and evidence map. Our next steps are expert-labelled real breaks, tiled-image stitching and broader coverage. The key result is a more accurate measurement of controlled missing arcs, with transparent limitations.

## Likely judge questions

**Is 98% the accuracy of biological damage detection?** No. It is mean arc-level F1 for controlled segmentation omissions on the eligible test subset.

**Why only 17 test cells?** Complete-cell analysis rejects edge-clipped components, ambiguous membrane pairing and missing predictions. 16 of 52 images yielded eligible cells; we report coverage rather than hiding exclusions.

**Is the test data independent?** The designated test split had no matching source tile names in the filename audit, but montage-level independence and augmentation overlap are not proven.

**What is new?** The representation-aware workflow, arc-projection support measurement and combination with image evidence; we did not train a new segmentation network or establish literature-wide novelty.

**Why use pixels?** The physical scale has not been verified for individual exported images. Pixel units are the primary results.

**Does the image-evidence score identify true damage?** No. It responds to the controlled contrast-loss manipulation and provides a heuristic reason for expert review.

# LaminaMorph methods

Area uses positive pixel count. Skeleton length sums axial and diagonal links avoiding corner shortcuts. Components use 8-connectivity. Largest skeleton fraction counts skeleton pixels in the largest connected skeleton relative to all skeleton pixels. Fragmentation depends on field boundaries and annotation coverage. Width is twice the Euclidean distance to a background pixel centre, sampled at degree-two skeleton pixels whose disk avoids unknown regions and image edges. This digital proxy can overestimate narrow widths, especially at coarse sampling. CV is population SD divided by mean. Hue saturates at 300 nm. Candidate interruptions are mutually nearest internal endpoints in different components within 500 nm, with a valid connecting line. This exploratory cutoff can join unrelated structures and miss longer gaps. Review on original images. No biological diagnosis or validated new patterns.

## TEM

We paired event1 images with event2 reference masks. Nine of 46 fields had annotations. We grouped related views to limit overlap across two reciprocal splits. Patient independence is unconfirmed. At 20 epochs, E4 achieved 59.61% and 41.01% mean Dice in the four- and five-field groups. E5 at 100 epochs achieved 62.53% and 37.41%. Giving each field equal weight yields 49.28% and 48.57%, respectively. The deployed E6 trained on all nine fields for 50 epochs and lacks independent evaluation.

## SBF-SEM

The web app uses E4 fold 0 with S3 decoder adaptation on one annotated section. Manual mask propagation in the serial viewer provides suggestions for review. The separate [S4–S6 experiments](tools/sem/README.md) compare predictions after spatial registration. All measurements are two-dimensional.

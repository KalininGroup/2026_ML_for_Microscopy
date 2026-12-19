# Inputs, decisions and limits

A prediction pair enters the experiment when both raw endpoints have unique links in the smoothed detector readout. An accepted pair must then meet the reference conditions in the protocol. When there are no candidates, we record the field, its reference count and its lost opportunities. A percentage for zero accepted pairs is undefined.

**Keep the two comparisons separate.** In the challenge task the unit is an image. The official scorer records detection, localization and confidence at fixed image coverage. The files in history retain those earlier results. Here the unit of action is a proposed spacing within a field. We report the number of usable retained pairs both per returned proposal and relative to the reference spacings available in the original readout. Selecting pairs changes no coordinate and cannot raise the original detector F1.

## Evidence map

* [The challenge](https://github.com/DL4EM/michack3-trustworthy-atoms/tree/cd3a2869c19a840492ccdd50ed6e9e414465baf3) defines the detection and image-confidence problem. The earlier team used its matching rule and starter. The MIT notice accompanies the archived results.
* [H. Eliasson, data and localization weights](https://zenodo.org/records/10887716), [paper](https://doi.org/10.1038/s41524-024-01360-0) and [code revision](https://github.com/benke97/ParticleLocSeg/tree/09d3bf9aaec550b55c1cc03c305ad65aea949fae). The procedural variants and labelled experimental images have different roles. The base-scene split does not prove that the pretrained network has never seen a similar specimen.
* [Wei, Blaiszik, Morgan and Voyles](https://doi.org/10.18126/E73H-3W6N). The earlier audited HDF5 had 233,921,879 bytes and SHA-256 1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f. The challenge contributor confirmed matching bytes. The catalogue mismatch remains. The raw subset and separate displayed series follow the organizer correction in the protocol.
* [Ghosh et al., Sm-BFO data](https://doi.org/10.5281/zenodo.4555979) and [associated research](https://www.nature.com/articles/s41524-020-00396-2). The previous analysis had checked fitted locations, axes and alignment. Only the centre windows after the prior calibration are used. Fitted labels can inherit biases of the images being tested.
* These materials include derived crops, converted coordinates, noise variants, archived readouts, Gaussian filtering and overlays. Retain the source attribution and [CC BY 4.0 conditions](https://creativecommons.org/licenses/by/4.0/) from the applicable source records. Model weights and papers are not bundled.

The local freeze and result seals help detect unintentional changes. They are not independent certification. A repeated run on one machine checks the calculation. It cannot validate a real calibration, specimen identity or reliability in hardware.

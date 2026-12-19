# Weak peaks in four remaining MoS₂ misses

**Modality note.** The visual crops from Zenodo 11065629 are HRTEM, as described in the [source paper](https://pubs.acs.org/doi/abs/10.1021/acs.nanolett.4c02391). Their results are separate from the STEM validation.

The four reference points below were visually transcribed by the assistant in an earlier audit. The raw images have no verified human point labels. The distances refer to the nearest proposed detection in native pixels. The scoring tolerance is two pixels.

| Crop center | Reference x,y | Observation |
| --- | --- | --- |
| 2000,1000 | 51,31 | Closest proposal still about 13 px away after reducing smoothing and the intensity cutoff. No isolated peak was resolved by the tested settings. |
| 2000,1000 | 38,54 | A peak appears at 0.012 nm smoothing with a nearest distance of 2.08 px. Larger smoothing removes the candidate. |
| 2000,1000 | 65,55 | A peak appears within 0.89 px at 0.012 nm smoothing and disappears at 0.016 nm and above. |
| 3000,3000 | 91,63 | The fine readout already localized a peak within 0.20 px. The coarse 0.040 nm readout missed it, so cross-scale agreement excluded it. |

An initial interior insertion experiment recovered one match across these crops and added one unmatched peak. The frozen edge-only rule instead asks for agreement between 0.012 and 0.022 nm readouts within 1.5 px. It requires a position within 0.10 nm of the scored border, at least 0.145 nm from existing detections, and two existing neighbors within 0.21 nm that subtend an obtuse angle. It does not change retained coordinates.

## Fixed evaluation

| Panel | Local repair matches / unmatched | Edge repair matches / unmatched |
| --- | ---: | ---: |
| Two development crops | 48 / 0 | 49 / 0 |
| Two fresh visual-reference crops | 49 / 0 | 49 / 0 |

The fresh crops are nonoverlapping with the earlier crops and come from the same monolayer acquisition. The visual point transcription and the algorithm were committed before the new crops were scored. The fresh test showed neither gain nor extra unmatched detections. No complete public human point annotations were verified. AtomID-Net reports automatic Findfoci labels, STEM-EELS publishes model predictions, and the autonomous fabrication project describes hand-labelled support examples for classifying sites. These sources do not provide full human column coordinates for the requested test. [Image archive](https://zenodo.org/records/11065629) · [AtomID-Net](https://onlinelibrary.wiley.com/doi/10.1002/smsc.202300031) · [Dynamic STEM-EELS](https://zenodo.org/records/10798656) · [Autonomous fabrication](https://www.nature.com/articles/s41524-026-02025-w)

```sh
PYTHONPATH=src python -m atoms_challenge.mos2_visual --weak-repair \
  --archive data/raw/mos2-author-source.zip \
  --annotations results/mos2-visual-crops-extension.json --out outputs/mos2-weak-extension
```

On the 68 previously examined Dynamic STEM-EELS views, the edge-only rule left all 30,839 matches unchanged and added one unmatched prediction (1,476 → 1,477). The option therefore remains experimental. The current evidence supports recovery of one specific edge peak without establishing a general recall gain at unchanged precision.

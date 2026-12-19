# Sources, contributions and terms

[Project overview](../README.md) · [Rebuild guide](rebuild.md)

## Team and prior work

Urban Mandal studied pixel classification, disagreements among readouts, digital reprocessing and repeat scans. Klemen Rajer studied patch occupancy, revision of quick estimates, detector confirmation and fixed-area mask placement. Both approaches contribute to the combined rule.

Pre-event work covered the starter protocol, costs, possible controls and failure modes. Prior DINOv2 work informed the comparison. The team had seen results and failures on these three specimens before revising the controller. The evaluation is exploratory. OpenAI Codex assisted with implementation, experiments, audits, writing and figures. Claude contributed scientific critique and presentation review. The replay makes decisions through numerical image analysis.

## Images and derived data

Björn-Ivo Bachmann, Marie Stiefel, Martin Müller and Frank Thomas Mücklich (2026). *A Systematically Designed Open-Access SEM Dataset and Robustness Benchmark for Machine Learning-Based Microstructure Segmentation: A High-Chromium Cast Iron Case Study*. HCCI v1, [Zenodo 21931379](https://doi.org/10.5281/zenodo.21931379), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The project uses the [48-view Helios NanoLab selection](https://github.com/DL4EM/michack3-reliable-sem/blob/9521d94c5ecef9b7bf823643dae11a317b577593/data/selection.csv) at 10 kV. We extracted greyscale windows, isolated the magenta carbide class from multiclass annotations, packed that layer into bits and computed model outputs, measurements and comparisons. The same attribution applies to these transformations. The annotations are approximate. No data author endorsement is implied.

- [data/maps](../data/maps/) contains numerical outputs from the frozen encoders and donor-trained classifiers. Position prefixes match [locations.csv](../data/locations.csv). Keys ending in `original` and `fixed` share one stored array when bit-identical. An absent filtered grid means the fixed-head check did not require smoothing.
- [data/targets](../data/targets/) contains the packed binary carbide layer for each original field. The [index](../data/fields.json) supplies its shape. [calibration.csv](../data/calibration.csv) contains only the historical donor readings used for the interval experiment.
- [reference](../reference/) contains archived comparisons from the final experiment and its supporting analyses. We standardised names and window identifiers across the centre, development and two shifted panels. Blank cells indicate unavailable diagnostics. The expected decisions are separate from the model inputs. The raw microscopy files, pretrained weights and fitted neural probes are excluded.

## Methods and third-party notices

- [DL4EM reliable SEM starter](https://github.com/DL4EM/michack3-reliable-sem/tree/9521d94c5ecef9b7bf823643dae11a317b577593) at revision `9521d94c5ecef9b7bf823643dae11a317b577593`. The numerical helpers in [starter.py](../sem319/starter.py) retain the [MIT notice](licenses/DL4EM.txt).
- [HITL-SEM](https://github.com/PaulsonLab/hitl-sem/tree/b3b6e9697a84e27b7a6170240ee594f9758e77ba) informed the frozen-feature linear probe. Its [MIT notice](licenses/HITL-SEM.txt) is included.
- This work uses Meta's [DINOv3](https://arxiv.org/abs/2508.10104) materials through timm. See the [DINOv3 licence](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) and [pinned checkpoint](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/tree/30c1109559f65dea34316b0d4842d35c5771fe11).
- Meta's [DINOv2](https://arxiv.org/abs/2304.07193) runs through Transformers. The [model card](https://huggingface.co/facebook/dinov2-small) lists [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- Nobuyuki Otsu (1979), [A Threshold Selection Method from Gray-Level Histograms](https://doi.org/10.1109/TSMC.1979.4310076). The local readouts use the between-class variance criterion in different score spaces.

Third-party materials retain their own terms. The authors have not selected a project-wide licence for their original contributions.

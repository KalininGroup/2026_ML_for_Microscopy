# People, data and processing

**Author** — Rohitdutt Pujari. Individual entry for Challenge 3.25, ML for Microscopy Hackathon 3.

**Acknowledgments** — Kevin Zhang shared the SEM-FASTGym manuscript and PPO checkpoints. His feedback prompted evaluation from random offsets, holding out acquisition groups, explaining failures and measuring sequential motion and image counts. No endorsement or independent hardware validation is implied.

## Data and software

* Kevin Zhang and colleagues, [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The package includes metadata, features, derived trajectories, selected frames and figures. The replay and video show selected images with annotations and rescaling. Synthetic extensions come from the upstream simulator. [Repository revision](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) and [upstream MIT notice](../data/SEM-FASTGym-LICENSE.txt). The full raw volumes, private preprint and supplied PPO weights are excluded.
* P. J. Schubert and colleagues, [DeepFocus](https://doi.org/10.1038/s41467-024-45042-3), [data v1.0](https://zenodo.org/records/8416524), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We computed new directional contrasts and aggregated scores from the original ZIPs. The [source archive](https://zenodo.org/records/8422791) helped interpret the acquisition metadata. We did not redistribute the images or use the authors' pretrained model.
* [MIT](../LICENSE) covers the original project software. The data, cited works, trademarks and narration retain their own terms.

## Timeline

| Date in Germany | Work |
|---|---|
| Before kickoff on 15 December 2026 | Literature review, setup, preliminary controller work, nested-range experiment and eight-field pilot on the released recordings. |
| 15–16 December | Boundary and window tests, joint-probe experiments, replay development and comparison with supplied policies. |
| 16–17 December | Iterative single-axis tuning, grouped training, stopping tests, focus-first policies and matched jump analysis. |
| 17 December | Calibration checks on the DeepFocus archive, reproducibility checks, video, summary and interactive release. |

This snapshot reorganizes an ongoing research folder. It does not contain its entire Git history. Earlier results guided later choices. Withholding data during a model fit cannot undo prior inspection of the same volumes. Local hash records establish file identity, not a third-party timestamp or external preregistration.

Codex assisted with study design, code, experiments, data checks, figures and writing. Claude Fable 5.2 reviewed selected evidence and proposed alternatives. This was not an independent replication. ElevenLabs synthesized the English narration. No language model chose microscope moves. The literature search is recorded in [Literature.md](Literature.md). No live microscope was operated.

## Record of changes

The focus-only primary rule failed. The agreement arm was defined before the focus experiment and evaluated as a secondary comparison. The later matched control was designed after observing that result. Its locked test used the same recordings. See the [focus study](focus/Protocol.md), [matched study](agreement/Protocol.md), [matched decision](../results/agreement/decision.json) and [scorer changes](agreement/Scoring.md).

The original code fingerprints in the study records refer to the private research layout. Portable scripts in this bundle use relative paths, compact imports and separate entry points. The manifest covers this release. The package includes historical results for context. Replaying a historical study may require its original setup. The current controller, the matched experiment, operator traces, orientation fits, per-date refit, raw feature check and external sign test have dedicated entry points.

The earlier [Focus](../Focus.html) and [Combined](../Combined.html) explorers describe intermediate designs. Use [Results](../Results.html) for the current comparison.

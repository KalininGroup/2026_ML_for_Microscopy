# Sources, scope and contributions

## Project history

Ricardo Fitas selected the Cascade Hunters challenge and directed the project. A private exploratory effort before the hackathon studied transfer between the Wong and Oh STM scans, including how calibration affects apparent asymmetry. Those scans and that question were familiar before this entry. That prior work must be considered when interpreting the exercise with the published angles.

This entry develops a generative inverse model for the challenge, fits the replaced test split, and studies which measurements can identify a material or a change in it. The paired acquisition experiments, matched crops, independent audits, additional solver calculations, transfer and intervention studies and their checks were undertaken for this entry. The challenge kit, data, Hamiltonian, solver and literature below are external work.

**AI assistance was extensive.** Anthropic Claude Code designed and implemented the principal challenge fits and several control studies, including the mismatch ladder, transfer calibration and optical analysis. Claude Code also fixed the [follow-up threshold rule](limit/policy.json) using calibration data and an earlier test summary. OpenAI Codex coordinated and reviewed the work, independently reproduced the fits, implemented further numerical and statistical checks, designed and ran the paired, GPU solver and intervention experiments, and assembled the report and this release. Both systems contributed to code, hypothesis generation, interpretation, debugging, writing and figures. The numerical estimates come from the programs and cited inputs. The scientific conclusions require human review. No model service is queried at inference time.

## Evaluation history

- The December 15, 2026 test replacement used new IDs and a secret seed. We evaluated development data and additional simulations with available labels. We had no organiser test labels. Agreement between predictors on the secret split is descriptive.
- The four STM fits used a view of the public measurements that omitted published twists. A numerical GPU pilot on one panel preceded the written estimation plan. The four predictions were archived before the project compared them against the reported angles. The [timeline](results/real/TIMELINE.json) gives the order of events. This is a label-masked fit with a frozen table. Public availability of the sources, prior work on two devices and the possibility of model familiarity limit blinding.
- The CT-QMC reader originally paired numerically sorted labels with spectra in file order. The corrected reader sorts paired blocks. A compatibility flag regenerates the two historical uncertainty entries affected by this ordering. The reported point estimates and all Task 2 predictions are unchanged.
- Analyses designed after seeing measurements are identified as follow-ups. A time-stamped protocol describes the choices made before a particular calculation. It cannot confer external registration or independent replication.
- A follow-up projection of solver differences required a correction. The original software reused fields at the wrong filling on 11 of 86 candidates. The [correction record](portability/README.md) gives both outcomes and an independent refit. Both versions reject a transportable interpretation. The prediction tables used a different estimator, with no such projection.
- The results in this repository do not represent an official score or an endorsement by organisers, authors or service providers.

## Software and theory

| Source | Use |
| --- | --- |
| [Cascade Hunters kit](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d) | Public data API, parameter inputs, forward simulation, reference estimator, scoring definitions and notebook recipes. Adaptations include profiled fits and new matched simulations. [MIT notice](THIRD_PARTY/cascade-hunters/LICENSE). |
| [tbg-ipt](https://github.com/omniscale-ai/tbg-ipt/tree/ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a) | IPT and self-consistency equations, Hartree–Fock terms and continuation. Adapted for new sweeps, fast projected resolvents and verification. Includes code derived from Gautam Rai’s [TBLG_ordered](https://github.com/gautamra/TBLG_ordered). [MIT notices](THIRD_PARTY/tbg-ipt/LICENSE). |
| G. Rai, L. Crippa et al., [Phys. Rev. X 14, 031045 (2024)](https://doi.org/10.1103/PhysRevX.14.031045) | THF model, DMFT, CT-QMC comparison and chemical-potential convention. The CT-QMC spectra were provided to the challenge by L. Crippa. |
| D. Călugăru et al., [arXiv:2303.03429](https://arxiv.org/abs/2303.03429) | Microscopic parameters. Values at further angles were transcribed and compared with overlapping tabulated values. |
| D. Călugăru et al., [arXiv:2509.18256](https://arxiv.org/abs/2509.18256) | Iterative perturbation theory for moiré graphene heavy fermions. |
| L. S. Shapley, [A Value for n-Person Games](https://doi.org/10.1515/9781400881970-018), 1953 | Allocation of a profiled loss difference among four groups of pixels. |

## Data and transformations

The [pinned challenge release](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc) supplies the IPT library, simulated observations, selected CT-QMC spectra and curated experimental arrays. The challenge lists its code-generated IPT and pseudo-experimental data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CT-QMC reference is credited separately above. We compute fits, comparisons and derived diagnostics. The interactive display uses fitted angle decisions in windows. The raw reference spectra and experimental arrays are not distributed here.

The demonstration also includes rendered images. We used the cited CT-QMC reference and IPT templates to simulate observations through an energy and gate response and converted those observations into false-colour maps. They illustrate the estimator on synthetic signals. These renderings are distinct from the numerical source tables, which remain with their custodians.

The following experimental sources are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as specified in the corresponding metadata. The challenge converted the files to common arrays. We select panels and ranges, detrend, resample, compare and derive summary statistics. These changes and their interpretation are our responsibility.

| Authors | Study and data | Our use |
| --- | --- | --- |
| D. Wong et al. (2020) | [Nature](https://doi.org/10.1038/s41586-020-2339-0) · [Zenodo](https://doi.org/10.5281/zenodo.3653524) | Figure 1c, both STM scans |
| M. Oh et al. (2021) | [Nature](https://doi.org/10.1038/s41586-021-04121-x) · [Zenodo](https://doi.org/10.5281/zenodo.5722484) | Figures 1c and 1d, STM |
| Y. Choi et al. (2021) | [Nature Physics](https://doi.org/10.1038/s41567-021-01359-0) · [Zenodo](https://doi.org/10.5281/zenodo.5173159) | Figure 4a, independent device and different site |
| Z. Zhang et al. (2026) | [Nature Communications and source data](https://doi.org/10.1038/s41467-026-76179-y) | Figure 2c, chemical potential |
| Q. Hu et al. (2025) | [Nature Communications](https://doi.org/10.1038/s41467-025-64520-w) · [Zenodo](https://doi.org/10.5281/zenodo.17066806) | Figure 1c, optical reflectance |

The Xiao and Yu data folders are outside the download inventory. A separate local comparison uses two Yu et al. panels shared for this hackathon with written permission by Jiachen Yu and Ben Feldman of the Feldman group, Stanford University. We thank the group for making this comparison possible. No open licence is assumed. The panels are excluded from this repository and its download code. Seek permission from the authors before sharing their files.

We also thank J. Xiao and S. Ilani, Weizmann Institute, for sharing two chemical-potential measurements with permission for MIC Hackathon 3. See [J. Xiao et al. (2026)](https://doi.org/10.1038/s41586-026-10378-x) and [U. Zondiner et al. (2020)](https://doi.org/10.1038/s41586-020-2373-y). We report only aggregate tests of a model using the supplied filling coordinate. The files are excluded from this repository and its download code. Use only separately authorised local copies. The preceding Stanford comparison follows [J. Yu et al. (2022)](https://doi.org/10.1038/s41567-022-01589-w).

Upstream terms, including the two MIT licences linked above, remain in force for their respective material. No new blanket licence is asserted for the original project contributions. Please cite the relevant primary sources and this repository if referring to these results.

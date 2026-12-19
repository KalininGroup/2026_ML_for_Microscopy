# Cascade Hunters: inverse identification and experimental transfer

Dobromir Nowak, sole contributor. Microscopy Hackathon 3, Miro challenge **2.3**.

We recover the three generating parameters of distorted synthetic graphene spectra with a ResNet18 inverse model and test how far the inference transfers to real measurements. Nearest-grid projection gives 60/60 exact identifications on the official development split; hidden-test performance is unknown. A calibration-aware template matcher scores 0.9500 against the organizer baseline's 0.8333 on the same 60 cases. These development results do not validate real-sample parameter recovery.

- [Project summary](submission/project_summary.pdf): scientific contribution and limitations (two pages).
- [Presentation](submission/presentation.pptx) ([PDF](submission/presentation.pdf)). Video is not included.
- [Predictions](submission/predictions.csv): 240 official public test IDs, `id,theta,eps,w0w1`.
- [Run the analysis](submission/README.md): exact inputs, commands and reproducibility record.
- [Supporting results](submission/results/): recorded metrics, feature diagnostics and real-template fits.

The training and nuisance-validation sets share 86 physical grid points. Experimental estimates disagree between methods and depend on calibration, spectral coverage and observation-model assumptions. We report these limits rather than treating synthetic identification as proof of real physical recovery. No calibrated parameter uncertainties or new off-grid solver results are claimed.

## Quick inference

Use Python 3.12 and the setup in [submission/README.md](submission/README.md). From the repository root, with the frozen organizer dataset revision selected and the saved checkpoint available:

```powershell
python task2/predict.py --split test --checkpoint submission/artifacts/resnet18_checkpoint.pt
```

## Attribution and scope

Built on the MIT-licensed [organizer starter kit](https://github.com/omniscale-ai/cascade-hunters), organizer commit `8939a6f`, and [tbg-ipt](https://github.com/omniscale-ai/tbg-ipt). The [organizer challenge documentation](docs/index.md), notebooks and baseline remain available in the source checkout. The code licence is [LICENSE](LICENSE); data retain their individual source terms.

Theory: Rai, Crippa et al., *Phys. Rev. X* **14**, 031045 (2024); THF parameters: Calugaru et al., arXiv:2303.03429. QMC reference: Lorenzo Crippa, supplied with the challenge. ResNet18: He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016, initialized during training with torchvision's ImageNet-pretrained weights; inference loads the saved team checkpoint with `weights=None` and does not download initialization weights.

Experimental figures use Wong et al., Nature **582**, 198–202 (2020), [paper](https://doi.org/10.1038/s41586-020-2339-0), [data](https://doi.org/10.5281/zenodo.3653524); Oh et al., Nature **600**, 240–245 (2021), [paper](https://doi.org/10.1038/s41586-021-04121-x), [data](https://doi.org/10.5281/zenodo.5722484); and Choi et al., Nat. Phys. **17**, 1375–1381 (2021), [paper](https://doi.org/10.1038/s41567-021-01359-0), [data](https://zenodo.org/record/5173159). These three source datasets are CC BY 4.0; the challenge conversions and our normalization/feature overlays are described in the supporting evidence. Restricted Xiao/Yu raw data are not redistributed.


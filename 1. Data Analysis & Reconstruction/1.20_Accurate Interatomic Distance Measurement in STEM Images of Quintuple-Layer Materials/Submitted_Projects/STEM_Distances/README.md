# U-Net vs Atomap for atomic-column localisation in In₂Se₃ STEM images

**AI/ML for Microscopy Hackathon 3 (Dec 15–17, 2026) · Challenge 1.20: Accurate Interatomic Distance Measurement in STEM Images of Quintuple-Layer Materials**

Team: Nastaran Pourshab


## How to run

1. Get the challenge dataset (`datasets_In2Se3`, folder `N1000_clean10_low0_high90`) from the organisers. It is not included here.
2. Install the packages: `pip install -r requirements.txt`
3. Open the notebook and run all cells. On Kaggle or Colab, use a GPU; the notebook finds the dataset under `/kaggle/input` automatically, or set the environment variable `DATA_ROOT` to the folder containing `labels.csv`.

Training takes about 10 minutes on a single GPU. To skip training, load the saved weights:

```python
model = UNet().to(DEV)
model.load_state_dict(torch.load("unet_best.pt", map_location=DEV))
```


Challenge 1.11 basement-membrane segmentation - Model 1 (trained ONLY on the challenge data)

Training data: the 9 labelled TEM images of the challenge (NOMAD upload NE1mfyAZTMGXYMzBg_bhCQ). No external images.
Model: average of two U-Nets, each trained on all 9 images for 1500 steps at 12 nm/px:
  final.pt      ImageNet ResNet34 encoder, augmentation --aug 2   (97,911,447 bytes)
  final_cem.pt  CEM1.5M ResNet50 encoder (Conrad & Narayan, CC-BY 4.0), --aug 1  (130,443,083 bytes)
Cross-validated accuracy (3-fold, 9 images): centre-line F1 0.797, Dice 0.651.
Results on all 46 TEM images: median BM thickness 148 nm (IQR 111-200), 1926 um of centre line.

The files were split into 6.5 MB parts because of an upload size limit. To rebuild:
  cat final.pt.part* > final.pt
  cat final_cem.pt.part* > final_cem.pt
  sha256sum final.pt final_cem.pt     # must print:
  40d661d050358c46552592712e1d231e98a2b4d155a3836d50b24e6ae5235212  final.pt
  11fbb3da930b91b1fad671a0d2d3a518c5c25b7b47a9ae3700254c7616cb4c0d  final_cem.pt
(Windows PowerShell: cmd /c copy /b final.pt.part00+final.pt.part01+... final.pt, or use Git Bash with the commands above.)

Use: put both files in models/ of the repository https://github.com/yotatameguchi-boop/bm-segmentation, then
  python run_pipeline.py image.tif --px_nm 3.38 --out results/
The pipeline averages models/final.pt and models/final_cem.pt automatically.

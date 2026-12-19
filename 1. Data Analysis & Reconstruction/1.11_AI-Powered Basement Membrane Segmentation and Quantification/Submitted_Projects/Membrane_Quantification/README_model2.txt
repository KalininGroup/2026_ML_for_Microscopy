Challenge 1.11 basement-membrane segmentation - Model 2 (challenge data + Juliet's 6 extra images)

Training data: the 9 labelled TEM images of the challenge (NOMAD upload NE1mfyAZTMGXYMzBg_bhCQ)
plus 6 extra images with masks from Juliet (bio01-bio06; thin line masks widened to 90 nm).
Model: average of two U-Nets, each trained for 1500 steps at 12 nm/px:
  m2_final.pt      ImageNet ResNet34 encoder, augmentation --aug 2   (97,928,158 bytes)
  m2_final_cem.pt  CEM1.5M ResNet50 encoder (Conrad & Narayan, CC-BY 4.0), --aug 1  (130,444,356 bytes)

Cross-validated accuracy on the 9 challenge images (3-fold, ImageNet part only):
  Model 2: centre-line F1 0.724, Dice 0.583
  Model 1: centre-line F1 0.747, Dice 0.605  (same setup without the extra images)
  -> the extra images did not improve accuracy on the challenge data (2 of 9 images better,
     mean -0.023, 95% CI [-0.05, +0.002]).

The files were split into 6.5 MB parts because of an upload size limit. To rebuild:
  cat m2_final.pt.part* > m2_final.pt
  cat m2_final_cem.pt.part* > m2_final_cem.pt
  sha256sum m2_final.pt m2_final_cem.pt     # must print:
  6d006bef8bd32cf621f15d760d403caa88680fbcb030c81e9badf8f140e5be07  m2_final.pt
  c097a3459d61595b8ed99c4cfadb2e33306e015dfc6bf0bccba7623639bbfd04  m2_final_cem.pt
(Windows PowerShell: cmd /c copy /b m2_final.pt.part00+m2_final.pt.part01+... m2_final.pt, or use Git Bash.)

Use: put both files in models/ of https://github.com/yotatameguchi-boop/bm-segmentation, then
  python run_pipeline.py image.tif --px_nm 3.38 --out results/ --models "models/m2_final*.pt"

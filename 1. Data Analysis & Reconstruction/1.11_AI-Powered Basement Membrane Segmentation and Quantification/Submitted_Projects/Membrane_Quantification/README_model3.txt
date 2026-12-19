Challenge 1.11 basement-membrane segmentation - Model 3 (trained ONLY on Juliet's 6 extra images)

Training data: 6 extra images with masks from Juliet (bio01-bio06; thin line masks widened to 90 nm).
No challenge images were used for training, so all 9 labelled challenge images are a clean test set.
Model: average of two U-Nets, each trained for 1500 steps at 12 nm/px:
  m3_final.pt      ImageNet ResNet34 encoder, augmentation --aug 2   (97931770 bytes)
  m3_final_cem.pt  CEM1.5M ResNet50 encoder (Conrad & Narayan, CC-BY 4.0), --aug 1  (130445565 bytes)

Accuracy on the 9 challenge images:
  Model 3 ensemble: centre-line F1 0.478, Dice 0.341, precision 0.680, recall 0.375
  Model 1 ensemble (3-fold CV): centre-line F1 0.797, Dice 0.651
  -> Model 3 finds the BM where it is clear but misses most of it.

The files were split into 6.5 MB parts because of an upload size limit. To rebuild:
  cat m3_final.pt.part* > m3_final.pt
  cat m3_final_cem.pt.part* > m3_final_cem.pt
  sha256sum m3_final.pt m3_final_cem.pt     # must print:
  3f000eabb641f829b614ebf7f3ffa41f301fbfeec60949490e40ca56376ce7a4  m3_final.pt
  6ac0109f1b8fa2c2982393b9fd07c1653fa907dc4dabd78f8760d48258db1200  m3_final_cem.pt
(Windows PowerShell: cmd /c copy /b m3_final.pt.part00+m3_final.pt.part01+... m3_final.pt, or use Git Bash.)

Use: put both files in models/ of https://github.com/yotatameguchi-boop/bm-segmentation, then
  python run_pipeline.py image.tif --px_nm 3.38 --out results/ --models "models/m3_final*.pt"

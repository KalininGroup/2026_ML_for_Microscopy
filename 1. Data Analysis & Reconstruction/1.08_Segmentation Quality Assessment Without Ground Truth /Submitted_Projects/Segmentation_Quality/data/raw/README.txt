RAW DATA (not stored in git)

Download the three challenge datasets from Zenodo, unzip them, and put them
here so the folders look exactly like this:

  data/raw/
    CryoET_Synaptic_Vesicle/            vesicles, Zenodo 24830753
      image/                              CryoET001.tiff ... CryoET047.tiff
      segmentations/                      CryoET001_pred_002.tif ... (8 per volume)
      sample_groundtruth/                 CryoET008_gt.tiff, CryoET020_gt.tiff,
                                          CryoET024_gt.tiff, CryoET030_gt.tiff,
                                          CryoET042_gt.tiff
    synchrotron CT/                     placenta, Zenodo 24831145
      image/                              WL001.tif ... WL020.tif
      segmentations/                      WL001_pred_012.tif ... (10 per volume)
      sample_groundtruth/                 WL011_gt.tif, WL019_gt.tif
    2D cryogenic plasma/                lamellae, Zenodo 24786597
      data.csv                            one row per image: image + 4 label paths
      labels.csv
      key.csv                             which label was proofread (answers;
                                          needed only to train the lamellae model)
      batch_01/ ... batch_07/
        adaptive_polish/
          sem-A/          sem-A_labels/   img_0001.tif ...
          sem-B/          sem-B_labels/
          sem-C/          sem-C_labels/
          sem-D/          sem-D_labels/

Notes
- Sub-folders are searched, so the three top folder names may differ, but keep
  the image/, segmentations/ and sample_groundtruth/ folders inside each 3D set
  and the batch_*/adaptive_polish/ layout for the lamellae.
- Unzip as downloaded. Extra files from macOS zips (__MACOSX/, .DS_Store) are
  harmless and can be deleted.
- Do not rename, convert or compress any file. The cache and the lamella
  results depend on the original files (a compressed copy gave different
  lamella numbers).
- Do not use Zenodo record 21804785: the organisers' rules forbid it.

Then run, from the repo folder:
  pip install -r requirements.txt
  python main.py rank
  python main.py check      (must print PASS for all three)

# DINO_on_real_data

Shows that the DINOv2 segmentation model does not give a better carbide area fraction on real SEM data when it gets
more images (views) of the same region, and that its certainty (folded_mean, entropy_mask) does not indicate otherwise.

Open `DINO_on_real_data.ipynb` to see the results: it is saved with all outputs, including the overview plot per view
combination. The folder contains the model (`dino_model.py` and `model/`: DINOv2 backbone, its code and the three
trained heads) and the two certainty measures.

The SEM images and ground-truth masks are not included, so the notebook cannot be rerun from this folder alone.
They come from the HCCI SEM dataset v1 (Bachmann, Stiefel, Müller, Mücklich; Zenodo, doi:10.5281/zenodo.21931379,
CC BY 4.0); the notebook describes the file layout it expects. Installation: `pip install -r requirements.txt`.

Licences: DINOv2 code and weights (Meta) Apache 2.0, see `model/dinov2_code/LICENSE`.

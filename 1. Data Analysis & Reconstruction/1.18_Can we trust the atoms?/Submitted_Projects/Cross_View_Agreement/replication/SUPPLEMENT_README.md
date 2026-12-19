# Replication supplement for "Can we trust the atoms?"

This optional add-on to `trust_atoms_submission` holds the large files of the supplementary
held-out replication: synthetic scenes 30–499, 5640 images. Every file is a byte-identical copy
from the frozen project (freeze v4).

| Path | Content |
|---|---|
| `data/prepared/ladder-replication/images/` | 5640 prepared NPZ images (derived from ParticleLocSeg, CC BY 4.0; see the core package's `README.md` for attribution and the changes made) |
| `outputs/replication/view_predictions.csv` | Raw- and Gaussian-view detections for all replication images |
| `outputs/replication/methods/` | Contract-format predictions and official evaluation for every fusion candidate |
| `outputs/replication/final/` | Final Gaussian-only predictions under each image-confidence ranking, with official evaluation |

The core package already contains the replication summaries: `replication_results.json`,
`per_image_final.csv`, the replication manifest and Figure S1. The supplement is needed only to:

* run `scripts/reproduce_all.py --include-replication`;
* inspect per-method replication predictions.

**Use.** Extract the supplement into the core package root so that the folders merge, then
verify it:

```powershell
Expand-Archive trust_atoms_replication_supplement.zip -DestinationPath <path to trust_atoms_submission>
```

```powershell
python -I -B verify_package.py --supplement
```

`SUPPLEMENT_MANIFEST.json` lists the SHA-256 of every file.

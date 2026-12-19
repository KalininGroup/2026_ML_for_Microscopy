# Data sources and rights

The MIT license applies to the FAITH software and its original software
documentation. Dataset content retains the rights stated in its source
record. Python dependencies retain their own licenses.

| Source | Material in this release |
| --- | --- |
| [Synaptic-vesicle CryoET challenge data](https://doi.org/10.5281/zenodo.24830753), CC0 1.0 | One lossless crop of CryoET020 and eight accompanying prediction masks in `example/`; a rendered excerpt in `preview/`; derived audit tables. |
| [Placenta synchrotron CT challenge data](https://doi.org/10.5281/zenodo.24831145) | Derived audit tables only. |
| [Cryo-FIB lamella SEM challenge data](https://doi.org/10.5281/zenodo.24786597), CC BY 4.0 | Derived audit tables only. |

Credit for the original images and mask data belongs to the dataset creators
listed in the linked deposits. The CryoET demonstration preserves the source
pixel values and label IDs. Crop bounds in Z, Y, X order are
`[35:75, 128:384, 128:384]`, with inclusive starts and exclusive stops. The
preview stretches grayscale for display and adds a mask outline and a review
box to a single section. The source dataset files remain unchanged.

See [RESULTS.md](RESULTS.md) for coverage and scoring notes. The archive does
not contain the supplied reference labels, the SEM answer key, or unpublished
microscopy data.


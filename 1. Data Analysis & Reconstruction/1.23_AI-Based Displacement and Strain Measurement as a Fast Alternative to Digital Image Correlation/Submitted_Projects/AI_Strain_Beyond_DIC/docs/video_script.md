# Video script (2 minutes)

**Title card (0:00-0:08)** - *"AI strain beyond DIC - dense sub-pixel displacement and strain from SEM images, with a map of where not to trust it."* Microscopy Hackathon 3, challenge 1.23.

**1. The problem (0:08-0:25)**
*Visual: the two SEM pairs; the crack appearing in the x2500 image.*
"In an in-situ test the microscope takes an image every few seconds. Classical digital image correlation solves one optimisation per point per image, so strain maps usually arrive after the test is over. We want displacement and strain before the next image arrives - with DIC-level accuracy, a few hundredths of a pixel, and an honest statement of where the result is unreliable."

**2. Idea (0:25-0:50)**
*Visual: schematic - reference + current image warped back -> RefineNet -> residual displacement + sigma; loop 3x.*
"DIC repeats a Gauss-Newton step for every subset. We learn that step once and apply it to every pixel in parallel. A small U-Net, 0.8 million parameters, looks at the reference image and the current image warped back with the current estimate, and predicts the remaining displacement and its own uncertainty. It never sees a real displacement field: it is trained only on synthetic pairs with exact ground truth - procedural gamma/gamma-prime microstructures, speckle, and crops of the real SEM reference, deformed by translations, strains, shear bands and fracture-mechanics cracks."

**3. Accuracy (0:50-1:10)**
*Visual: bar charts per field type; FEM figure.*
"On held-out textures it beats our carefully implemented IC-GN DIC overall: 0.022 versus 0.032 pixel displacement error, 0.05 versus 0.07 percent strain error. It is marginally worse on perfectly homogeneous fields, and clearly better where deformation is heterogeneous - cracks and shear bands. On finite-element fields it never saw - grains, pores, notches, strain localisation - it stays ahead: 0.032 versus 0.042 pixel. Pretrained optical flow (RAFT) alone is four times worse: the sub-pixel regime needs domain-specific training."

**4. Confidence (1:10-1:25)**
*Visual: crack example: error map next to confidence map; reliability diagram.*
"Each pixel gets a calibrated confidence: the probability that its error is below 0.1 pixel. It combines the network's own sigma, the disagreement of a 3-model ensemble and a forward-backward check. It is well calibrated, AUROC 0.98 with a calibration error of 0.05, and it lights up exactly at cracks and bands."

**5. Real data and speed (1:25-1:50)**
*Visual: real DIC vs AI strain maps; accuracy-vs-speed plot; live dashboard.*
"On the real SEM pairs the AI field agrees with DIC to 0.014 to 0.037 pixel on the x1000 pair, and it runs in about half a second for one model, 1.6 seconds with the ensemble and confidence - versus four and a half minutes for CPU DIC - per 3-megapixel frame on a gaming GPU, with a live dashboard and a virtual extensometer. Two honest surprises: a GPU-vectorised classical DIC is also fast - so speed is partly an implementation problem - and on the very noisy x2500 image the network was out of its training distribution until we added SEM-like noise to training - and its mean confidence there is still only 0.29, telling the user not to trust it blindly."

**6. Close (1:50-2:00)**
*Visual: repo URL.*
"Everything - generator, FEM test, DIC baseline, network, uncertainty and the negative results - is open source at github.com/Jesus-OP/ai-strain-beyond-dic."

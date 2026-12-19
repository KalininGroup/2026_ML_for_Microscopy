Submission for Microscopy Hackathon 3 problem 1-09. The first part is solved in the "imaging" folder and the second part is solved in the "diffraction" folder. Work was performed in separate VSCode workspaces.


Results for scoring are contained in "predictions.csv". 

Part A and Part B results are also in separate .csv files in their respective folders. 


## Part A method
See imaging/CTF_Part_A.ipynb

Part A (/imaging) solves for astigmatism and defocus values using power spectrum images generated from an FFT of each case image. 
The notebook reads the case images from the kit, each image is converted to power spectrum, and then a "rotate-and-integrate" method is applied. A static integration mask is put over the image, the un-masked section is integrated, then the image is rotated by a user-specified amount and the next visible slice is integrated. Viewing this dataset of integrations as a waterfall plot shows the characteristic rings as higher intensity ridges or waves. 
Dark rings are clearer on most images: these are used to fit a Gaussian function (dip) in the radial direction. Images are not smoothed or otherwise altered before fitting.
The points on these rings are converted to defocus values, and those defocus values are fit across angles, giving defocus, astigmatism, and axis. 

Defocus (nm), astigmatism (nm) and astigmatism degree values are output into a .csv matching the format of "predictions.csv" given in the challenge description.

## Part B method
See diffraction/diffractionSVC.py

Part B (/diffraction) solves for a crystal structure and cubic lattice parameter given a set of diffraction patterns and a set of candidate structures (Si, SrTiO3, Au).
This file generates a set of possible diffraction patterns in a set of zone axes and trains a support vector classifier on them. This is then used to predict the structure of experimental diffraction patterns after background subtraction through a radial average subtraction followed by a rolling ball method followed by a morphological opening operation.
Test samples were required to have the same number of features as the training set. In the interest of not training a new model for each diffraction pattern, this meant that the number of points per pattern had to match the number of points in the pattern which had the least points (4 points at large camera lengths). While this should be enough to index a pattern, the performance of the model was hindered and patterns with few visible spots had lower confidences. Noise was relatively inconsequential, as Bragg spots were able to be appropriately identified.
Once these predictions were made, lattice parameters were calculated for each spot and averaged across the pattern.

Specimen predictions and cubic lattice parameters are output into a .csv matching the format of "predictions.csv" given in the challenge description.

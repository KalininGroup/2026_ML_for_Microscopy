# Automated Mistilt Estimation from CBED Patterns

## Overview

This project explores a computational approach for estimating specimen mistilt from convergent beam electron diffraction (CBED) patterns acquired using transmission electron microscopy (TEM). The algorithm combines mirror symmetry analysis, edge detection, and geometric feature extraction to estimate the magnitude and direction of specimen mistilt relative to a zone axis.

The objective is to estimate the angular deviation in the alpha (α) and beta (β) tilt directions directly from diffraction patterns using conventional image processing techniques.

## Methodology

1. **Image preprocessing:** Load TIFF diffraction patterns, crop the images, and apply logarithmic intensity scaling and Gaussian filtering.

2. **Central disk detection:** Identify the bright-field disk using Difference of Gaussians (DoG) blob detection, Canny edge detection, and iterative circle fitting. Recenter each diffraction pattern using the fitted disk position.

3. **Angular calibration:** Determine the angular pixel size (mrad/pixel) using the known convergence semi-angle and the measured bright-field disk radius.

4. **Mirror symmetry analysis:** Reflect each diffraction pattern about axes ranging from 0° to 180°. Calculate the normalized cross-correlation between the original and reflected images within an annular region to identify the dominant mirror symmetry axis.

5. **Feature detection:** Apply Canny edge detection and the probabilistic Hough transform to identify linear features within the diffraction pattern.

6. **Intersection clustering:** Calculate the intersections between detected lines and the dominant symmetry axis. Identify the dominant cluster of intersections and use its median position to estimate a common intersection point.

7. **Mistilt estimation:** Construct a displacement vector from the diffraction pattern center to the estimated intersection point. Apply a rotational correction and convert the displacement into angular estimates of α and β mistilt.

8. **Performance evaluation:** Compare estimated tilt values against known specimen tilt values and calculate absolute estimation errors.

## Dependencies

- NumPy
- SciPy
- Matplotlib
- scikit-image
- scikit-guess (skg)
- OpenCV

## Outputs

- Centered diffraction patterns
- Dominant mirror symmetry axes
- Normalized cross-correlation as a function of reflection angle
- Detected lines and intersection distributions
- Estimated mistilt magnitude and direction
- Estimated alpha and beta tilt components
- Comparison against known tilt values

## Limitations

The accuracy of the method depends on central disk detection, angular calibration, the visibility of diffraction features, and the selection of image processing parameters. The current implementation is an exploratory approach that requires further validation across different diffraction conditions and material systems.
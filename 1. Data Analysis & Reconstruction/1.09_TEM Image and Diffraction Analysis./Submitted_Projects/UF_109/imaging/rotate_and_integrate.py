## rotate-and-integrate dependencies
import pandas as pd
import numpy as np, matplotlib.pyplot as plt
from PIL import Image


## this code is adapted from the rotate-and-integrate function in IsoDAT2D; https://github.com/ButalaResearchGroup/IsoDAT2D


def image_rotation_ps(image, angle, show = False, center = None):
    """
    This function rotates the combined image by a user specified angle amount, if the angle specified is 1, the result is that the combined image is rotated by one degree
    Parameters:
        image (2D array): The image of the combined spots and calibration.
        angle (int): The angle of rotation.
        """
    ## we can keep center as None -- leftover from beam centering in X-ray images. will edit if need be
    if center is None:
        beam_row, beam_col = image.shape[0] // 2, image.shape[1] // 2
    else:
        beam_row, beam_col = center

    pil_format = Image.fromarray(image)
    ## pil format takes 0.5 off of pixel coordinates
    rotated_image = pil_format.rotate(angle, center =(beam_col + 0.5, beam_row + 0.5))
    rotated_image = np.array(rotated_image)

    if show == True:
        ## display the rotated image
        plt.figure(figsize=(10, 10))
        plt.imshow(rotated_image, cmap='magma')
        plt.title("Rotated Image")
        plt.show()

    return rotated_image



def integrate_image_ps(image, resolution = None, mask = None, show = False, radial_range = None, center = None):
    """
    Integrate the image at each rotation interval--
    Parameters:
      image (2D array)
      resolution
      mask (fixed integration mask)
      radial_range (to constrain feature position with varied mask slices)
      center (leftover from use with X-ray data, where beam is offset from image center. we will keep as None)
    """
    if center is None:
          beam_row, beam_col = image.shape[0] // 2, image.shape[1] // 2
    else:
          beam_row, beam_col = center

    y, x = np.indices(image.shape)
    r = np.hypot(y - beam_row, x - beam_col)

    # largest circle fully inside the array, so rotated corners never enter the average
    r_max_fit = min(beam_row, beam_col, image.shape[0] - 1 - beam_row, image.shape[1] - 1 - beam_col)
    r_min, r_max = (0, r_max_fit) if radial_range is None else radial_range
    r_max = min(r_max, r_max_fit)

    if resolution is None:
        resolution = int(r_max - r_min)
    valid = (r >= r_min) & (r < r_max)

    if mask is not None:
        valid &= ~np.asarray(mask, dtype=bool)
    edges = np.linspace(r_min, r_max, resolution + 1)
    sums, _ = np.histogram(r[valid], bins = edges, weights = image[valid])
    counts, _ = np.histogram(r[valid], bins = edges)
    with np.errstate(invalid = 'ignore', divide = 'ignore'):
        I = np.where(counts > 0, sums / counts, np.nan)

    q = 0.5 * (edges[:-1] + edges[1:])

    if show == True:
        #plot the 1D image
        plt.figure(figsize=(10, 10))
        plt.plot(q, I)
        plt.title("1D integration")
        plt.show()

    return q, I


def rotate_and_integrate_ps(image, angle_of_rotation, resolution = None, mask = None, center = None, radial_range = None, plot = True):
    """
      Input image and integration mask, rotate by a user-specified angle, integrate the un-masked area of the image, repeat
      Parameters:
        image (2D array)
        angle_of_rotation (int)
        resolution
        mask
        center (keep as None)
        radial_range (keep as None)
        plot (False skips the waterfall plot, e.g. when looping over many images)
    """
    ## create a dataframe to store the 1D integrations
    df = pd.DataFrame()

    ## calc number of steps for degrees
    n_steps = int(360 / angle_of_rotation)

    ## using 180 deg -- image is symmetrical
    angles = np.linspace(0, 180, n_steps, endpoint=False)

    ## create lists to store data
    intensity_data = []
    angle_labels = []

    ## Create a loop that rotates the combined image
    for i, angle in enumerate(angles):
        ## rotate the input image
        rotated_image = image_rotation_ps(image, angle, center = center);
        ## integrate the rotated image
        ang_sq, I = integrate_image_ps(rotated_image, resolution, mask, show = False, radial_range = radial_range, center = center);
        ## Add the 1D integration to the dataframe
        ## Store data
        intensity_data.append(I)
        angle_labels.append(f"{angle:.3f}")

    ## Create DataFrame all at once
    df = pd.DataFrame(np.array(intensity_data).T, columns=angle_labels)

    if plot:
        ## create a waterfall plot of the 1D integrations, where each dataset is moved up on the y axis by a multiple of .5
        plt.figure(figsize=(10, 10))

        for angle in angles:
            plt.plot(ang_sq, (df[f"{angle:.3f}"]+ angle*0.15), alpha = .55, c = 'black')
        plt.xlabel('units of integrated power spectrum')
        plt.ylabel('Intensity')
        plt.title("Waterfall Plot of Integrations")
        plt.show()

    return ang_sq, df


def generate_mask_slices(array, width, num_slices, offset = 5, shape = None, center = None, plot = True):
  """
  """
  if array is None:
      if center is None:
          center = ((shape[0] - 1) / 2, (shape[1] - 1) / 2)
      row, col = np.indices(shape)
      array = np.degrees(np.arctan2(row - center[0], col - center[1]))
  open_region = np.zeros(np.shape(array), dtype = bool)

  # Open the slices for the positive values
  for i in range(num_slices):
      start = i * (width + offset)
      end = start + width
      open_region |= (array >= start) & (array <= end)
  # Open the slices for the negative values
  for i in range(num_slices):
      start = - (i + 1) * (width + offset)
      end = start - width
      open_region |= (array >= end) & (array <= start)

  inverted_mask = ~open_region

  if plot == True:
      plt.figure()
      plt.imshow(inverted_mask)

  return inverted_mask


def create_mask_wedge(array, slices, offset = 5, width = 0.5, gits = False, center = None):
    """

    """
    shape = array.shape
    if center is None:
        ## from fftshift
        center = (shape[0] // 2, shape[1] // 2)
    row, col = np.indices(shape)
    chi = np.degrees(np.arctan2(row - center[0], col - center[1]))

    masks = []
    mask_half = np.zeros(shape, dtype=bool)
    mask_half[shape[0] // 2:] = True

    for i in slices:
        masks.append(generate_mask_slices(chi, width, i, offset = offset))
        print('Mask with {} slices created'.format(i))
    if gits == True:
        gits_masks = []
        for i in range(len(masks)):
            masks_p = masks[i] + mask_half
            gits_masks.append(masks_p)
            plt.imshow(masks_p)
        return gits_masks

    return masks


def create_mask_line(img, width, plot = True):
    """
    This function creates a mask for the azimuthal integrator from a TIFF file.

    Parameters:
        img (2D array): takes shape for mask
        width (int): The width of the line of interest
    """
    image = img

    # Get the center point (assuming square image)
    center = image.shape[0] // 2

    # Create the mask
    mask = np.ones_like(image)
    mask[center-width:center+width, center:] = 0

    if plot:
        # Display the mask
        plt.figure(figsize=(5, 5))
        plt.imshow(mask, cmap='viridis')
        plt.title("Mask")
        plt.show()

    return mask



"""Read masks and images, and write tables. Used by measure_tem_thickness.py."""

import csv

import h5py
import numpy as np
from PIL import Image


NX_IMAGE = 'entry1/measurement/event1/image1/image_2d'
NX_MASK = 'entry1/measurement/event2/image1/image_2d'


def axis_step_nm(axis):
    """Pixel size in nm along one axis of a NeXus image."""
    units = axis.attrs.get('units', '')
    if isinstance(units, bytes):
        units = units.decode()
    scale = {'nm': 1, 'um': 1000, 'µm': 1000, 'μm': 1000}.get(units)
    steps = np.diff(axis[:])
    if scale is None or not len(steps) or not np.allclose(steps, steps[0]) or steps[0] == 0:
        raise ValueError(f'Unsupported pixel calibration in {axis.name}')
    return abs(float(steps[0])) * scale


def load_input(path, pixel_nm=None):
    """Return the mask, its pixel size in nm (row, column), and the image if there is one."""
    if path.suffix.lower() == '.nxs':
        with h5py.File(path) as file:
            group = file.get(NX_MASK)
            if group is None:
                raise ValueError(f'No annotation in {path.name}')
            mask = group['real'][:]
            spacing = axis_step_nm(group['axis_j']), axis_step_nm(group['axis_i'])
            image = file[NX_IMAGE]['real'][:]
    else:
        if pixel_nm is None:
            raise ValueError('A predicted mask needs a pixel size.')
        if path.suffix.lower() == '.npy':
            mask = np.load(path, allow_pickle=False)
        else:
            with Image.open(path) as mask_image:
                if getattr(mask_image, 'n_frames', 1) != 1:
                    raise ValueError('Use a single 2-D mask per file.')
                mask = np.asarray(mask_image)
        spacing = pixel_nm, pixel_nm
        image = None
    if mask.ndim != 2 or not np.isin(mask, (0, 1, 255)).all():
        raise ValueError('Expected a 2-D binary mask with values 0/1 or 0/255.')
    if image is not None and image.shape != mask.shape:
        raise ValueError('Image and mask must have matching, aligned pixel grids.')
    return mask.astype(bool), spacing, image


def write_csv(path, header, rows):
    """Write rows to a CSV file."""
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

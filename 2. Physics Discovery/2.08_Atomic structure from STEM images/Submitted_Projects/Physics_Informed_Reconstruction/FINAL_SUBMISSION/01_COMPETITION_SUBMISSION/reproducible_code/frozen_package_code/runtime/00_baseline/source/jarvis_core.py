"""JARVIS ReadTheDocs source extract with local data adapters. See NOTICE.txt and source_code_audit.md."""
import numpy as np
from typing import List
from scipy.interpolate import interp1d
def gaussian(x, sigma):
    """Get Gaussian profile."""
    return np.exp(-(x**2) / (2 * sigma**2))

def lorentzian2(x, gamma):
    """Get Lorentziann profile."""
    return (
        gamma / 2 / (np.pi * (x**2 + (gamma / 2) ** 2)) / (2 / (np.pi * gamma))
    )

lorentzian=lorentzian2

class Lattice:
    def __init__(self,L):
        self.L=np.asarray(L); self.abc=np.linalg.norm(self.L,axis=1)
    def cart_coords(self,f):return np.asarray(f)@self.L
    def lattice(self):return self.L

class Atoms:
    def __init__(self,lattice_mat,elements,coords,cartesian=False,props=None):
        self.lattice_mat=np.array(lattice_mat);self.lattice=Lattice(self.lattice_mat)
        self.cart_coords=np.asarray(coords) if cartesian else self.lattice.cart_coords(coords)
        self.props=props or ['']*len(elements)
        self.atomic_numbers=self.elements=list(elements)

    def lattice_points_in_supercell(self, supercell_matrix):
        """
        Adapted from Pymatgen.

        Returns the list of points on the original lattice contained in the
        supercell in fractional coordinates (with the supercell basis).
        e.g. [[2,0,0],[0,1,0],[0,0,1]] returns [[0,0,0],[0.5,0,0]]

        Args:

            supercell_matrix: 3x3 matrix describing the supercell

        Returns:
            numpy array of the fractional coordinates
        """
        diagonals = np.array(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1],
            ]
        )
        d_points = np.dot(diagonals, supercell_matrix)
        mins = np.min(d_points, axis=0)
        maxes = np.max(d_points, axis=0) + 1

        ar = (
            np.arange(mins[0], maxes[0])[:, None]
            * np.array([1, 0, 0])[None, :]
        )
        br = (
            np.arange(mins[1], maxes[1])[:, None]
            * np.array([0, 1, 0])[None, :]
        )
        cr = (
            np.arange(mins[2], maxes[2])[:, None]
            * np.array([0, 0, 1])[None, :]
        )
        all_points = ar[:, None, None] + br[None, :, None] + cr[None, None, :]
        all_points = all_points.reshape((-1, 3))

        frac_points = np.dot(all_points, np.linalg.inv(supercell_matrix))

        tvects = frac_points[
            np.all(frac_points < 1 - 1e-10, axis=1)
            & np.all(frac_points >= -1e-10, axis=1)
        ]
        assert len(tvects) == round(abs(np.linalg.det(supercell_matrix)))
        return tvects

    def make_supercell_matrix(self, scaling_matrix):
        """
        Adapted from Pymatgen.

        Makes a supercell. Allowing to have sites outside the unit cell.

        Args:
            scaling_matrix: A scaling matrix for transforming the lattice
            vectors. Has to be all integers. Several options are possible:
            a. A full 3x3 scaling matrix defining the linear combination
             the old lattice vectors. E.g., [[2,1,0],[0,3,0],[0,0,
             1]] generates a new structure with lattice vectors a' =
             2a + b, b' = 3b, c' = c where a, b, and c are the lattice
             vectors of the original structure.
            b. An sequence of three scaling factors. E.g., [2, 1, 1]
             specifies that the supercell should have dimensions 2a x b x
             c.
            c. A number, which simply scales all lattice vectors by the
             same factor.

        Returns:
            Supercell structure. Note that a Structure is always returned,
            even if the input structure is a subclass of Structure. This is
            to avoid different arguments signatures from causing problems. If
            you prefer a subclass to return its own type, you need to override
            this method in the subclass.
        """
        scale_matrix = np.array(scaling_matrix, np.int16)
        if scale_matrix.shape != (3, 3):
            scale_matrix = np.array(scale_matrix * np.eye(3), np.int16)
        new_lattice = Lattice(np.dot(scale_matrix, self.lattice_mat))

        f_lat = self.lattice_points_in_supercell(scale_matrix)
        c_lat = new_lattice.cart_coords(f_lat)

        new_sites = []
        new_elements = []
        new_props = []
        for site, el, p in zip(self.cart_coords, self.elements, self.props):
            for v in c_lat:
                new_elements.append(el)
                tmp = site + v
                new_sites.append(tmp)
                new_props.append(p)
        return Atoms(
            lattice_mat=new_lattice.lattice(),
            elements=new_elements,
            coords=new_sites,
            cartesian=True,
            props=new_props,
        )

class STEMConv(object):
    """Module to simulate STEM images using convoltuin approximation."""

    def __init__(
        self,
        atoms=None,
        output_size=[50, 50],
        power_factor=1.7,
        gaussian_width=0.5,
        lorentzian_width=0.5,
        intensity_ratio=0.5,
        nbins=100,
        tol=0.5,
        crop=False,
    ):
        """Intitialize the class."""
        self.atoms = atoms
        self.output_size = output_size
        self.power_factor = power_factor
        self.gaussian_width = gaussian_width
        self.lorentzian_width = lorentzian_width
        self.intensity_ratio = intensity_ratio
        self.nbins = nbins
        self.tol = tol
        self.crop = crop





    def superpose_deltas(self, positions, array):
        """Superpose deltas."""
        z = 0
        shape = array.shape[-2:]
        rounded = np.floor(positions).astype(np.int32)
        rows, cols = rounded[:, 0], rounded[:, 1]

        array[z, rows, cols] += (1 - (positions[:, 0] - rows)) * (
            1 - (positions[:, 1] - cols)
        )
        array[z, (rows + 1) % shape[0], cols] += (positions[:, 0] - rows) * (
            1 - (positions[:, 1] - cols)
        )
        array[z, rows, (cols + 1) % shape[1]] += (
            1 - (positions[:, 0] - rows)
        ) * (positions[:, 1] - cols)
        array[z, (rows + 1) % shape[0], (cols + 1) % shape[1]] += (
            rows - positions[:, 0]
        ) * (cols - positions[:, 1])
        return array








    def simulate_surface(
        self,
        atoms: Atoms,
        px_scale: float = 0.2,
        eps: float = 0.6,
        rot: float = 0,
        shift: List = [0, 0],
    ):
        """Simulate a STEM image.

        atoms: jarvis.core.Atoms material slab
        px_scale: pixel size in angstroms/px
        eps: tolerance factor (angstroms)
        for rendering atoms outside the field of view
        rot: rotation about the image center (degrees)
        shift: rigid translation of field of view [dx, dy] (angstroms)

        """
        shift = np.squeeze(shift)
        output_px = np.squeeze(self.output_size)  # px

        # field of view size in angstroms
        view_size = px_scale * (output_px - 1)

        # construct a supercell grid big enough to fill the field of view
        cell_extent = atoms.lattice.abc[0:2]  # np.diag(atoms.lattice_mat)[:2]

        cells = ((view_size // cell_extent) + 1).astype(int)
        # print ('cells',cells)
        atoms = atoms.make_supercell_matrix((3 * cells[0], 3 * cells[1], 1))

        # Set up real-space grid (in angstroms)
        # construct the probe array with the output target size
        # fftshift, pad, un-fftshift
        x = np.fft.fftfreq(output_px[0]) * output_px[0] * px_scale
        y = np.fft.fftfreq(output_px[1]) * output_px[1] * px_scale
        r = np.sqrt(x[:, None] ** 2 + y[None] ** 2)

        # construct the probe profile centered
        # at (0,0) on the periodic spatial grid
        x = np.linspace(0, 4 * self.lorentzian_width, self.nbins)
        profile = gaussian(
            x, self.gaussian_width
        ) + self.intensity_ratio * lorentzian(x, self.lorentzian_width)
        profile /= profile.max()
        f = interp1d(x, profile, fill_value=0, bounds_error=False)
        intensity = f(r)

        # shift the probe profile to the center
        # apply zero-padding, and shift back to the origin
        margin = int(np.ceil(5 / px_scale))  # int like 20
        intensity = np.fft.fftshift(intensity)
        intensity = np.pad(intensity, (margin, margin))
        intensity = np.fft.fftshift(intensity)

        # project atomic coordinates onto the image
        # center them as well
        centroid = np.mean(atoms.cart_coords[:, :2], axis=0)

        # center atom positions around (0,0)
        pos = atoms.cart_coords[:, :2] - centroid

        # apply field of view rotation
        # (actually rotate the lattice coordinates)
        if rot != 0:
            rot = np.radians(rot)
            R = np.array(
                [[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]]
            )
            pos = pos @ R

        # shift to center of image
        pos += view_size / 2
        # apply rigid translation of atoms wrt image field of view
        pos += shift

        # select only atoms in field of view
        in_view = (
            (pos[:, 0] > -eps)
            & (pos[:, 0] < view_size[0] + eps)
            & (pos[:, 1] > -eps)
            & (pos[:, 1] < view_size[1] + eps)
        )
        # pos = pos[in_view]
        numbers = np.array(atoms.atomic_numbers)
        # numbers = numbers[in_view]
        atom_px = pos / px_scale  # AA / (AA/px) -> px

        # atom_px = atom_px + margin

        render = in_view
        # render = (
        #     (pos[:, 0] > 0)
        #     & (pos[:, 0] < view_size[0])
        #     & (pos[:, 1] > 0)
        #     & (pos[:, 1] < view_size[1])
        # )

        numbers_render = numbers[render]
        # # shift atomic positions to offset zero padding
        atom_px_render = atom_px[render] + margin

        # initialize arrays with zero padding
        array = np.zeros((1,) + intensity.shape)  # adding extra 1
        mask = np.zeros((1,) + intensity.shape)
        # print(f"intensity: {array.shape}")
        for number in np.unique(np.array(atoms.atomic_numbers)):

            temp = np.zeros((1,) + intensity.shape)
            temp = self.superpose_deltas(
                atom_px_render[numbers_render == number], temp
            )
            array += temp * number ** self.power_factor
            temp = np.where(temp > 0, number, temp)
            mask += temp[0]

        # FFT convolution of beam profile and atom position delta functions
        array = np.fft.ifft2(np.fft.fft2(array) * np.fft.fft2(intensity)).real

        # crop the FFT padding and fix atom coordinates relative to
        # the image field of view
        sel = slice(margin, -margin)
        array = array[0, sel, sel]
        mask = mask[0, sel, sel]
        # atom_px = atom_px - margin

        atom_px = pos[in_view] / px_scale
        numbers = numbers[in_view]

        return array, mask, atom_px, numbers

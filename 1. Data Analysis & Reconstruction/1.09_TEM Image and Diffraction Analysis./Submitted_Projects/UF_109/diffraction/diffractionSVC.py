import numpy as np
import os
from pymatgen.core.structure import Structure
from pymatgen.analysis.diffraction.tem import TEMCalculator
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.util.string import latexify_spacegroup, unicodeify_spacegroup
import plotly.graph_objects as go
import pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
import csv
from pathlib import Path
from photutils.profiles import RadialProfile
from scipy.interpolate import interp1d
from scipy.ndimage import grey_opening
from skimage.restoration import rolling_ball
from skimage.feature import peak_local_max
import matplotlib.pyplot as plt

# Import cases with names and metadata
cases = list(csv.DictReader(open(f"cases.csv")))

# Read in cif files to pymatgen Structure objects
def readCIF():
    dirname = "cifs"
    structures = {}
    for i, p in enumerate(os.listdir(dirname)):
        if p.endswith(".cif"):
            struct = Structure.from_file(os.path.join(dirname, p))
            structures[struct.reduced_formula] = struct
    return structures
structures = readCIF()

# Utility function to make a plot with different parameters to a calculator
def reversePlot(calc, pattern, rotation, strucTitle):
    if calc.symprec:
        if "U11_cif" in structure.site_properties:
            raise ValueError("symprec cannot be used with the U11_cif, ..., U12_cif site properties.")
        finder = SpacegroupAnalyzer(structure, symprec=calc.symprec)
        structure = finder.get_refined_structure()
    xs = []
    ys = []
    hkls = []
    intensities = []
    for index, row in pattern.iterrows():
        xs.append(pattern['Position'].iat[index][0])
        ys.append(pattern['Position'].iat[index][1])
        hkls.append(str(pattern['(hkl)'].iat[index]))
        intensities.append(pattern['Intensity (norm)'].iat[index])
    hkls = list(map(unicodeify_spacegroup, list(map(latexify_spacegroup, hkls))))
    data = [
        go.Scatter(
            x=xs,
            y=ys,
            text=hkls,
            hoverinfo="text",
            mode="markers",
            marker={
                "size": 8,
                "cmax": 1,
                "cmin": 0,
                "color": intensities,
                "colorscale": [[0, "black"], [1, "white"]],
            },
            showlegend=False,
        ),
        go.Scatter(
            x=[0],
            y=[0],
            text="(0, 0, 0): Direct beam",
            hoverinfo="text",
            mode="markers",
            marker={"size": 14, "cmax": 1, "cmin": 0, "color": "white"},
            showlegend=False,
        ),
    ]
    layout = dict(
        title="2D " + strucTitle + " Diffraction Pattern<br>Beam Direction: " + "".join(map(str, calc.beam_direction)) + " (rotated " + str(rotation) + " degrees)",
        font={"size": 14, "color": "#7f7f7f"},
        hovermode="closest",
        xaxis={
            "range": [-4, 4],
            "showgrid": False,
            "zeroline": False,
            "showline": False,
            "ticks": "",
            "showticklabels": False,
        },
        yaxis={
            "range": [-4, 4],
            "showgrid": False,
            "zeroline": False,
            "showline": False,
            "ticks": "",
            "showticklabels": False,
        },
        width=550,
        height=550,
        paper_bgcolor="rgba(100,110,110,0.5)",
        plot_bgcolor="black",
    )
    return go.Figure(data=data, layout=layout)

# Makes a diffraction pattern given a structure and imaging conditions
def makePattern(structure:Structure = None, orientation = (1, 0, 0),
                camera_length = 160, rotation = 0, cs = 1.2, strain = 0):
    struc = structure.copy()
    title = struc.reduced_formula
    if strain != 0:
        struc.apply_strain([strain, strain, strain])
    calc = TEMCalculator(camera_length=camera_length, beam_direction = orientation, cs = cs)
    pattern = calc.get_pattern(struc)
    initial = calc.get_plot_2d(struc)
    if rotation != 0:
        initial = rotatePattern(pattern, rotation, calc, strucTitle = title)
    return calc, pattern, initial
    # rotated = rotatePattern(pattern, rotation, calc)
    # rotated.show()
    
# Utility function to rotate a diffraction pattern
def rotatePattern(pattern, rotation, calc, strucTitle):
    rotatedPattern = pattern.copy()
    for i, spot in pattern.iterrows():
        prime = [pattern['Position'].iat[i][0]*np.cos(np.radians(rotation)) - pattern['Position'].iat[i][1]*np.sin(np.radians(rotation)),
                 pattern['Position'].iat[i][0]*np.sin(np.radians(rotation)) + pattern['Position'].iat[i][1]*np.cos(np.radians(rotation))]
        rotatedPattern.at[i, 'Position'] = prime
    rotated = reversePlot(calc, rotatedPattern, rotation, strucTitle)
    return rotated

# Calculates lattice parameter and strain when given points, structures, and possible plane indices
def calculate_params(prime, structures, training_orientations, structureMatch):
    dspacings = [1/(np.sqrt((point[0])**2 + (point[1]**2))) for point in prime]
    selections = []
    params = []
    for point in dspacings:
        ratios_minus_one_abs = [abs(((point/(structures[structureMatch].lattice.a/(np.sqrt(option[0]**2 + option[1]**2 + option[2]**2))))-1)) for option in training_orientations]
        selection = training_orientations[ratios_minus_one_abs.index(min(ratios_minus_one_abs))]
        param = point*np.sqrt(selection[0]**2 + selection[1]**2 + selection[2]**2)
        selections.append(selection)
        params.append(param)
    
    param_mean = np.mean(params)
    strain = (param/structures[structureMatch].lattice.a) - 1
    return param_mean, strain

# Prep training data space
training_orientations = [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 0), (2, 1, 1),
                         (2, 2, 0), (3, 0, 0), (2, 2, 1), (3, 1, 0), (3, 1, 1), (2, 2, 2),
                         (3, 2, 0), (3, 2, 1), (4, 0, 0), (3, 2, 2), (4, 1, 0), (3, 3, 0),
                         (4, 1, 1), (3, 3, 1), (4, 2, 0), (4, 2, 1), (3, 3, 2), (4, 2, 2),
                         (4, 3, 0), (5, 0, 0), (4, 3, 1), (5, 1, 0), (3, 3, 3), (5, 1, 1)]
training_set = {}
X = np.empty((len(structures)*len(training_orientations), 8))
Y = np.empty((len(structures)*len(training_orientations)))
matcher = {}

# Create training data using pymatgen
for x, structure in enumerate(structures.keys()):
    training_set[structure] = {}
    matcher[x] = structure
    for y, orientation in enumerate(training_orientations):
        training_set[structure][orientation] = {}
        df = pd.DataFrame(columns = ['Points', 'Intensities'])
        calc, pattern, initial = makePattern(structures[structure], orientation, camera_length = 160, rotation = 0, cs = 1.2)
        points = calc.get_positions(structures[structure], list(pattern["(hkl)"]))
        del points[(0, 0, 0)]
        intensities = [pattern.loc[pattern['(hkl)'] == point, 'Intensity (norm)'].item() for point in list(points.keys())]
        intensities = [intensity/max(intensities) for intensity in intensities]
        u_vector = points[list(points.keys())[0]]
        points_vectorized = [points[point]/np.sqrt((u_vector[0]**2) + (u_vector[1]**2)) for point in list(points.keys())]
        theta = np.arccos(np.dot(points_vectorized[0], [1, 0]))
        prime = [np.asarray([coordInit[0]*np.cos(theta) - coordInit[1]*np.sin(theta), coordInit[0]*np.sin(theta) + coordInit[1]*np.cos(theta)])
                 *(1/calc.get_interplanar_spacings(structures[structure], points = [list(points.keys())[0]])[list(points.keys())[0]])
                   for coordInit in points_vectorized]
        df['Points'] = prime
        df['Intensities'] = intensities
        df1 = df.sort_values(by = 'Intensities', ascending=False).head(4)

        training_set[structure][orientation]['Points'] = df1['Points'].values
        training_set[structure][orientation]['Intensities'] = df1['Intensities'].values
        training_set[structure][orientation]['Patterns'] = initial
        X[y + (x*len(training_orientations)),:] = [coord for subarray in df1['Points'].values for coord in subarray]
        label = [str(structure), str(orientation)]
        Y[y + (x*len(training_orientations))] = x

# Train SVM here on training data
clf = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(gamma='auto'), ensemble=False))
clf.fit(X, Y)
predictions = {}

# Prep test data
# Data import

diff_path = Path("data")
rows = {}
file_names = [file.name for file in diff_path.iterdir() if file.is_file()]
meta = {}
for row in cases:
   if row['part'] == 'diffraction':
        meta[row['case']] = {'counts_per_px': row['counts_per_px'],
                        'camera_length_mm': float(row['camera_length_mm']),
                        'k_per_px_invA': float(row['k_per_px_invA'])}

for item in diff_path.iterdir():
  with np.load(item) as data:
    pattern = data['pattern']
    name = item.name
    rows[name] = pattern

coord_dict = {}
coord_dict2 = {}
new_dict = {}
new_dict2 = {}

for key, item in rows.items():
    # Background removal
    scale = meta[key.split('.')[0]]['k_per_px_invA']
    aperture = 0.25/scale
    shape = item.shape

    edge_radii = np.arange(0, shape[0]//2)
    rp = RadialProfile(item, [shape[0]/2, shape[0]/2], edge_radii)
    leng = np.arange(shape[0]) - shape[0]/2
    xx, yy = np.meshgrid(leng, leng)
    r_matrix = np.sqrt(xx**2 + yy**2)
    r_coords = np.linspace(0, r_matrix.max(), len(rp.profile))
    interpolator = interp1d(r_coords, rp.profile, kind = 'linear', bounds_error = False, fill_value = 0)
    itemInterpCorr = np.maximum(0, item - interpolator(r_matrix))
    itemInterpCorr[r_matrix < aperture] = 0

    itemBall = rolling_ball(itemInterpCorr, radius = 10)
    itemCorrected = np.maximum(0, itemInterpCorr - itemBall)
    openImg = grey_opening(itemCorrected, size = (3,3))
    # Peak identification
    peaks = peak_local_max(openImg, min_distance = 10, threshold_rel = 0.2, exclude_border = False)

    coord_dict[key] = peaks
    coord_dict2[key] = peaks
    intensity_dict = {}
    intensity_dict2 = {}
    for value in peaks:
        max_intensity = item[value[0]+1, value[1]+1]
        max_intensity2 = openImg[value[0]+1, value[1]+1]
        intensity_dict[tuple([value[0]+1,value[1]+1])] = max_intensity
        intensity_dict2[tuple([value[0]+1,value[1]+1])] = max_intensity2
    
    coord_dict[key] = intensity_dict
    coord_dict2[key] = intensity_dict2

    # Pick 4 most intense peaks (use number of peaks in pattern with least to preserve data shape for SVC)
    n_largest = sorted(coord_dict[key].items(), key=lambda pair: -pair[1])[:4]
    n_largest2 = sorted(coord_dict2[key].items(), key=lambda pair: -pair[1])[:4]

    new_dict[key] = n_largest
    new_dict2[key] = n_largest2

    # Transform vectors to match rotation of training and scale to inverse Angstroms
    Uvec = new_dict2[key][0][0]
    U_vector = [Uvec[0] - (shape[0]/2), Uvec[1] - (shape[1]/2)]
    coords_vectorized = [[point[0][0] - (shape[0]/2), point[0][1] - (shape[1]/2)]/np.sqrt((U_vector[0]**2) + (U_vector[1]**2)) for point in new_dict2[key]]
    coords_corrected = [np.asarray([point[0][0] - (shape[0]/2), point[0][1] - (shape[1]/2)])*meta[key.split('.')[0]]['k_per_px_invA'] for point in new_dict2[key]]
    theta = np.arccos(np.dot(coords_vectorized[0], [1, 0]))
    prime = [np.asarray([coordInit[0]*np.cos(theta) - coordInit[1]*np.sin(theta), coordInit[0]*np.sin(theta) + coordInit[1]*np.cos(theta)]) for coordInit in coords_corrected]
    sample = np.asarray([coord for subarray in prime for coord in subarray]).reshape(1, -1)

    # Make predictions with SVC
    prediction = clf.predict(sample)
    prob = clf.predict_proba(sample)
    structureMatch = matcher[prediction[0]]
    probability = prob[0][int(prediction[0])]
    matched = structureMatch

    # Find second most likely parameters if strain is over 10%
    param_mean, strain = calculate_params(prime, structures, training_orientations, structureMatch)
    if abs(strain) > 0.1:
        second_highest = np.where(prob[0] == sorted(prob[0])[-2])[0][0]
        param_mean, strain = calculate_params(prime, structures, training_orientations, matcher[second_highest])
        probability = prob[0][second_highest]
        matched = matcher[second_highest]
    
    predictions[key] = {'Structure': matched, 'Parameter': param_mean, 'Strain': strain, 'Probability': probability}
    print(predictions[key])

    # Plot background removal
    fig, axes = plt.subplots(2, 2)
    fig.suptitle(f'Structure: {matched}, a = {param_mean:.3f} \u00c5 ({strain*100:.1f}% strain) at {probability*100:.1f}% probability.')
    lo, hi = np.percentile(item, [10, 98])
    ys = [a[0][0] for a in new_dict[key]]
    xs = [a[0][1] for a in new_dict[key]]
    ys2 = [a[0][0] for a in new_dict2[key]]
    xs2 = [a[0][1] for a in new_dict2[key]]
    axes[0, 0].imshow(item, cmap = 'gray', vmin = lo, vmax = hi)
    axes[0, 1].imshow(openImg, cmap = 'gray', vmin = lo, vmax = hi)
    axes[1, 0].imshow(openImg, cmap = 'gray', vmin = lo, vmax = hi)
    axes[1, 1].imshow(openImg, cmap = 'gray', vmin = lo, vmax = hi)
    axes[0, 0].plot(peaks[:,1], peaks[:, 0], 'r.')
    axes[0, 1].plot(peaks[:,1], peaks[:, 0], 'r.')
    axes[1, 0].plot(xs, ys, 'r.')
    axes[1, 1].plot(xs2, ys2, 'r.')
    plt.show()
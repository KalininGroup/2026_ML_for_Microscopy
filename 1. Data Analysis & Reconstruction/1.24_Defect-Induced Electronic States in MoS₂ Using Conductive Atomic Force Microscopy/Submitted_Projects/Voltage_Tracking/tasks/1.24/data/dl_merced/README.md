# Defect-Induced Electronic States in MoS<sub>2</sub> Using Conductive Atomic Force Microscopy
## Machine Learning for Microscopy Hackathon 3 Challenge, from University of California Merced (UC Merced)

This challenge involves analyzing raw conductive atomic force microscopy (C-AFM) current scans of defect impurities (hereafter labeled as "defects") on exfoliated MoS<sub>2</sub> flakes. The aim for this challenge is to develop a machine learning framework capable of automatically identifying, tracking, and classifying defects based on their current output at a range of voltages. This includes correcting for spatial drift, extracting the current response of defects as a function of applied bias voltage, and comparing their electronic behavior with that of the surrounding surface. Ultimately, the framework should identify voltage ranges associated with observable defects, including their potential mid-gap states, and without prior knowledge of the defect locations or characteristic voltages.

Below is information about the raw files and how to extract the data needed for the challenge, along with experimental information for reference.

---

## 1. Accessing Data and Content
The raw Igor Binary Wave (`.ibw`) files can be found in the following box folder: [ML-SPM Hackathon 3 Sets](https://ucmerced.box.com/s/spb7ag52o64ahdscqbahuyvs6evp7nsm).

The folder contains four folders, each containing a dataset of raw `.ibw` files and associated Current Trace scan images for reference (see File Naming and Ordering for details on each dataset). 
```
ML-SPM Hackathon 3 (2026) Sets/
├── Dataset 1/
│   ├── IBW/        # raw .ibw files (use these for the challenge)
│   └── Images/     # reference images from the Current Trace channel (not for analysis)
├── Dataset 2/
├── Dataset 3/
└── Dataset 4/
```

| Item | Description |
|---|---|
| `.ibw` files | Raw instrument data. These are the **input for the challenge**. |
| Reference images | Renderings of the **Current Trace** channel from the raw IBW files, one per scan. They are for quick visual inspection only. They are not the data you should analyze. |

---

## 2. Experiment Notes

- The sample is biased to induce a current flow through the tip-sample junction. 

---

## 3. File Naming and Ordering

The file follows the typical naming pattern:
```
MoS2_<file number>.ibw
```
The file number has room up to 9999, which means that 1 to 2 zeros will be present in the file name (e.g. `MoS2_0067.ibw`).

Each file is one of two scans that are associated with a single specific bias voltage. Thus, there are two scans of the defects that are subjected to the same bias voltage. 

The ordering of the scans is detailed in the table below:

| Dataset | Description |
|---|---|
| Dataset 1 (files 0024-0105) | 85 × 85 nm<sup>2</sup> scans of two defects subjected to discrete bias voltage steps of -0.1 V from +2 V to -2 V|
| Dataset 2 (files 0106-0187) | 85 × 85 nm<sup>2</sup> scans of two defects (same as dataset 1) subjected to discrete bias voltage steps of +0.1 V from -2 V to +2 V|
| Dataset 3 (files 0481-0562) | 10 × 10 nm<sup>2</sup> scans of one defects subjected to discrete bias voltage steps of -0.1 V from +2 V to -2 V|
| Dataset 4 (files 0563-0644) | 10 × 10 nm<sup>2</sup> scans of one defects (same as dataset 3) subjected to discrete bias voltage steps of +0.1 V from -2 V to +2 V|

**Note:** Datasets 1 and 2 cover the same defects with opposite sweep directions, as do Datasets 3 and 4. Datasets 1 and 3 sweep from +2 V to −2 V and Datasets 2 and 4 from −2 V to +2 V.

---

## 4. Structure of IBW Files

IBW is the native binary format of Igor Pro. Asylum Research instruments save each image as a **3D wave** with shape `(rows, columns, channels)`. Each layer is one channel, such as height, current or amplitude. The layer names are stored in the wave's dimension labels. The acquisition settings are stored as text in the **wave note**.

The table below lists channels typically recorded by *Asylum Research* AFMs.

| Channel | Description |
|---|---|
| Height | Topography from Z-piezo drive |
| Deflection | Cantilever bending / feedback error (edge-enhanced topography) |
| ZSensor | Topography from Z position sensor (no piezo hysteresis) |
| Current | Tip-sample current at the applied bias |
| Amplitude | Cantilever oscillation amplitude (error signal for tapping mode AFM) |
| Phase | Cantilever oscillation phase (captures energy dissipation from tip-sample interaction) |
| Lateral | Lateral (friction) signal (for Lateral Force Microscopy, LFM) |

The `.ibw` files given have the following channel configuration:

| Layer | Channel | Base Units |
|---|---|---|
| 0 | Height (Trace) | m | 
| 1 | Height (Retrace) | m | 
| 2 | Deflection (Trace) | m | 
| 3 | Deflection (Retrace) | m | 
| 4 | ZSensor (Trace) | m | 
| 5 | ZSensor (Retrace) | m | 
| 6 | Current (Trace) | A |
| 7 | Current (Retrace) | A |


**Things to check in the data:**
- **Array shape** is expected to be `(256, 256, 8)`, matching the 256 × 256 px scans and 8 layers outlined above.
- **Trace and retrace** are acquired in opposite scan directions. They can differ because of hysteresis, tip-sample dynamics and lateral offset.
- **Current** is stored in amperes (A). The values may be small, on the order of pA to nA, and may saturate at the amplifier limit at high bias (i.e. hitting a current ceiling/floor of &plusmn;20 nA).
- **Spatial drift** is present between consecutive scans and across the series. The rate of drift varies based on lab conditions and possible tip-sample interactions, and correcting it is part of the challenge.
- **Defect contrast depends on bias.** Some defects will vanish in the current scans at some voltages.
- **Scan size and offset** are in the wave note and the wave scaling. Use them to convert pixels to real-space units.

---

## 5. Reading Files in Python

The [`igor2`](https://pypi.org/project/igor2/) package reads IBW files:

```bash
pip install igor2 numpy matplotlib
```

```python
import matplotlib.pyplot as plt
from igor2 import binarywave

path = "ML-SPM Hackathon 3 Sets/Dataset 1/MoS2_0067.ibw" 
ibw = binarywave.load(path)
wave = ibw["wave"]

data = wave["wData"]                 # shape: (rows, cols, channels)
note = wave["note"].decode("latin-1")   # acquisition metadata as text
labels = wave["labels"]              # dimension labels (channel names are in the layer labels)

print(data.shape)
print(labels)
print(note[:500])

# Example: show one channel (verify the index against the labels first)
current_trace = data[:, :, 6]
plt.imshow(current_trace, cmap="inferno")
plt.colorbar(label="Current (A)")
plt.show()
```

Notes:
- Wave note keys vary by instrument and software version. Print the note first. The bias voltage, scan size, scan rate and setpoint are usually stored there as `Key: Value` lines.
- Some Igor versions return the axes in a different order. Check `data.shape` against the pixel count in the wave note before you rely on an axis order.
- Igor tools (Igor Pro, Gwyddion, SPIEPy and similar) can also open IBW files.

---

## 6. Reference Images

The images in each `Images/` folder were exported from the **Current Trace** channel of the raw IBW files. They are provided so you can quickly check that your own IBW reading gives the same contrast. Their color scale and orientation are for display and may not match the raw data exactly, so use the IBW data itself for all quantitative work.

The file names of the reference images incorporate the value of the applied bias voltage. For example, the image `MoS2_0067__neg0p100V.png` shows a "neg0p100V" suffix, meaning a bias of -0.1 V was applied during that scan (if a +0.1 V bias was applied, the suffix would be "pos0p100V").

---

## 7. Challenge

The challenge is to build a machine learning framework that, for each dataset and with no prior knowledge of defect locations or characteristic voltages:

1. Corrects spatial drift between consecutive images.
2. Detects and tracks individual defects across the full voltage range, including voltages where defect contrast is indistinguishable from the surrounding surface.
3. Generates *I-V* and *dI/dV-V* curves for individual defects, and compares them with the surrounding surface.
4. Classifies defects from their topography image and *I-V* and *dI/dV-V* curves.
5. Determines the voltage ranges associated with mid-gap states.
6. Is general enough to apply to other semiconducting materials and other bias-dependent scanning probe microscopy datasets.

Because each bias is scanned twice, you can use the repeat scans to estimate noise and reproducibility.

---

## 8. Contacts

Kevin Sutherland, Ph.D. :: ksutherland6@ucmerced.edu

Joshua R. Evans, B.S. :: joshuaevans@ucmerced.edu

If you find anything unclear or inconsistent in the data, please report it so we can fix it.

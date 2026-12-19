# Learned channel trained on medium-vs-medium pairs only

pairs: 4, steps: 3000, device: cpu, total 13563 s

mean margin_z over the placed tomograms:

channel
fused_all          26.72
fused_classical    17.77
intensity          12.03
learned            23.16
membrane           15.42

hits (best peak within 4 px of the joint-fit position):

channel
fused_all          12
fused_classical    12
intensity          12
learned            12
membrane           12

top peak per channel for the unreliable tomograms (y, x, z):

- ts_006: intensity (960, 145, 7.98); membrane (960, 145, 12.66); learned (960, 145, 16.64); fused_classical (960, 145, 12.91); fused_all (960, 145, 18.33)
- ts_008: intensity (318, 633, 10.16); membrane (268, 132, 10.73); learned (268, 132, 16.48); fused_classical (268, 132, 12.25); fused_all (268, 132, 17.66)

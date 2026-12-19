[exposure 1] IoU 0.1746 shift {'sx': 0, 'sy': 0} area_ratio 0.175
diagnosis: underexposure -> believed gain x0.95
[exposure 2] IoU 0.3035 shift {'sx': -1, 'sy': 0} area_ratio 0.533
diagnosis: drift -> believed drift (2,-1) + (-1,0)
[exposure 3] IoU 0.0 shift None area_ratio 0.0
diagnosis: nothing developed -> raise dose: believed gain x0.85, core x1.1
[exposure 4] IoU 0.632 shift {'sx': -1, 'sy': 1} area_ratio 0.943
diagnosis: drift -> believed drift (1,-1) + (-1,1)
[exposure 5] IoU 0.9492 shift {'sx': 0, 'sy': 0} area_ratio 0.949
[exposure 6] IoU 0.9549 shift {'sx': 0, 'sy': 0} area_ratio 0.955

IoU per exposure: [0.1746, 0.3035, 0.0, 0.632, 0.9492, 0.9549]
Diagnosis: rule-based loop finished
Where to Look Next: AI-Guided Correlative Microscopy
Microscopy Hackathon 3, challenge 1.22: Find It, Measure It
Problem
Microscope users spend a lot of time hunting for useful features. A bright or dark area can come from a change in material or from the shape of the surface. The measurements that help tell them apart, AFM for height and EDS for elements, are too slow to run everywhere.
What we built
A small Python tool with a one-page app. It ranks up to five regions worth measuring again, gives the evidence for each and suggests the next measurement.
1.  Load four backscattered-electron (BSD) detector images, the AFM height aligned to SEM, and Cu and Zn EDS maps.
2.  Keep the area AFM covered and remove the overall tilt.
3.  Fit the differences between opposite BSD detectors to AFM slope on the left half, build a height map, and test it on the right half.
4.  Cluster BSD signal, AFM slope and EDS to find regions.
5.  Label each region as composition, shape, both or unsure, and rank it by contrast strength.
Results on Cu-Zn brass
AFM covered 63% of the frame.
BSD height did not work on this sample. On the test half, its correlation with AFM was 0.07 and its RMSE was 0.0298. Assuming a flat surface gave 0.0269, which is better. We do not treat BSD height as reliable here, and it is not used in the ranking score.
Rank
Label
Main evidence
Suggested next step
1
Both
AFM slope 4.6, EDS 0.7
AFM + EDS
2
Both
BSD 3.5, AFM slope 3.2
AFM + EDS
3
Both
AFM slope 1.5, EDS 0.9
AFM + EDS
4
Composition
EDS 1.2
Longer EDS
5
Composition
EDS 1.1, BSD 0.7
Longer EDS
Evidence values are relative contrast scores, not physical units.
 
Left: BSD image with the five ranked spots. Middle: measured AFM height. Right: height estimated from BSD, which is not reliable here.
 
The app shows the accuracy check above the ranked table.
Limitations
• Only brass was tested. The polymer and superconducting wire data were not run.
• The ranking has not been checked against expert choices or follow-up measurements.
• It needs AFM data, so it cannot yet guide a user from SEM and BSD alone.
• The label thresholds were picked by hand, and EDS maps are signal strength, not concentration.
• We did not independently verify the AFM to SEM alignment supplied with the data.
Next steps
Find out why the BSD fit fails, starting with alignment and detector calibration. Then test on the polymer and wire samples, and check the ranked regions with new measurements.
Code
GitHub: [add your repository link]

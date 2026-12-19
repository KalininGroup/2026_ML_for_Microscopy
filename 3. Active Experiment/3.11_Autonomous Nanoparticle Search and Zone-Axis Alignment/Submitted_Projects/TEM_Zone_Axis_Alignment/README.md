# TEM_Zone_Axis_Align
Solution to ML in Microscopy Hackathon 3 (https://kaliningroup.github.io/mic_hackathon_3/) challenge 3.11: Autonomous nanoparticle search and zone-axis alignment (https://github.com/christophys/MLM3_Challenges/tree/main/tem_zone_axis). Particles are located, centered in FOV, aligned to the nearest zone axis, and a HRTEM image is taken.

To run, start the digital twin, run in the MLM3_Challenges directory with the following command:

python -m mlm3.zone_axis tem_zone_axis/za_solution.py --seed 2026

Note: include za_auto.py and eb_seg.py in the directory with za_solution.py. See the "TEM_Zone_Axis_Align_Document.pdf" for more details.

See us present the work here! https://www.youtube.com/watch?v=iLVALetbzJY


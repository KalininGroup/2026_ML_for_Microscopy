"""The table of free waves used by the simulators, from the three real maps in real.npz. Usage: python make_waves.py real.npz waves.npz"""
import sys, numpy as np, lever_sim as s
R = np.load(sys.argv[1], allow_pickle=True); real = [s.fine(R['%d_fw' % i].astype(float), float(R['%d_a' % i]), float(R['%d_phi' % i])) for i in range(3)]; np.savez(sys.argv[2], waves=s.wave_table(real))

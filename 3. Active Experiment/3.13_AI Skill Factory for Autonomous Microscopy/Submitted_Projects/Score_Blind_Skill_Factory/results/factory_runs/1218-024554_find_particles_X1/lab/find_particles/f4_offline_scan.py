"""f4: offline check of the focus fit (skill._contrast + parabola) on the saved through-focus images of f1."""
import pickle, importlib.util
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s1", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try1/skill.py")
s1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s1)
for seed in (172, 277):
    D = pickle.load(open(LAB + "f1_%d.pkl" % seed, "rb"))
    offs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    cs = np.array([s1._contrast(D["imgs"][o]) for o in offs])
    a, b, c = np.polyfit(offs, cs ** 2, 2)
    print(seed, "vertex", round(-b / (2 * a), 3), "expected", round(-D["true_df"][0.0] / 1000, 3),
          "range ratio", round((cs ** 2).max() / (cs ** 2).min(), 2))
    offs8 = np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cs8 = np.array([s1._contrast(D["imgs"][o]) for o in offs8])
    a, b, c = np.polyfit(offs8, cs8 ** 2, 2)
    print("   8-point vertex", round(-b / (2 * a), 3))

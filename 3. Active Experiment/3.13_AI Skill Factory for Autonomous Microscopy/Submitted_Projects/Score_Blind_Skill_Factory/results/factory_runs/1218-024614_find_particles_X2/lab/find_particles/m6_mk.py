"""make lab copy m6_x.py of the try0 skill with DEV_SIG as a module global (development only)"""
s = open('results/factory_runs/1218-024614_find_particles_X2/loop6/find_particles/try0/skill.py').read()
s = s.replace("dev = ndi.gaussian_filter(np.abs(r), 1.0 * sc)", "dev = ndi.gaussian_filter(np.abs(r), DEV_SIG * sc)")
s = s.replace("K_SIGMA = 3.0 ", "DEV_SIG = 1.0\nK_SIGMA = 3.0 ", 1)
open('results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/m6_x.py', 'w').write(s)
print('DEV_SIG' in s)

import shutil
import difflib

b = '<repo>/results/factory_runs/1218-025215_find_particles_X7/'
shutil.copyfile(b + 'loop4/find_particles/try3/skill.py', b + 'loop6/find_particles/try1/skill.py')
a = open(b + 'loop6/find_particles/try0/skill.py').read().splitlines()
c = open(b + 'loop6/find_particles/try1/skill.py').read().splitlines()
out = list(difflib.unified_diff(a, c, lineterm='', n=0))
open(b + 'lab/find_particles/diff_l4t3.txt', 'w').write('\n'.join(out))
print(len(out))

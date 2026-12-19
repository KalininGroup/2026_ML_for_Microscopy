R = '<repo>/results/factory_runs/1218-022446_find_particles_C/'
s = open(R + 'loop3/find_particles/try1/skill.py').read()
old = '''    pos = []
    for f in kept:
        vx, vy, eqd, a = f[:4]'''
new = '''    # fragments: a detection whose centre lies inside the footprint of a clearly larger detection is an outline
    # piece of that particle (cube edges, watershed pieces), not a particle of its own
    big = sorted(kept, key=lambda f: -f[5])
    kept2 = []
    for f in big:
        if any(g[5] > 1.3 * f[5] and math.hypot(f[0] - g[0], f[1] - g[1]) < 0.5 * g[5] for g in kept2):
            continue
        kept2.append(f)
    kept = kept2
    pos = []
    for f in kept:
        vx, vy, eqd, a = f[:4]'''
assert old in s
s = s.replace(old, new)
s = s.replace('- Positions = start readback', '- Fragments (a detection centred inside the footprint of a >1.3x larger one) are merged away.\n- Positions = start readback', 1)
open(R + 'loop3/find_particles/try3/skill.py', 'w').write(s)

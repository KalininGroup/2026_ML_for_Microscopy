"""Build try3/skill.py from the try2 skill by exact text patches (final version: try2 behaviour, plus the candidates of
unregistered tiles are not returned; the fine-sampling experiment of this try was negative and is documented only)."""

BASE = "<repo>/results/factory_runs/1218-025215_find_particles_X7"
SRC = BASE + "/loop5/find_particles/try2/skill.py"
OUT = BASE + "/loop5/find_particles/try3/skill.py"

s = open(SRC, encoding="utf-8").read()


def sub(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:60], n)
    s = s.replace(old, new)


sub('"""find_particles: list the powder particles of a wanted size and aspect ratio within +-3 um of the start view.\n',
    '''"""find_particles: list the powder particles of a wanted size and aspect ratio within +-3 um of the start view.

Status of this version (loop 5 try 3): detection, size / aspect selection, dose and magnification rule are the loop 5
try 2 code. One change: a tile that could not be registered against any neighbour (best cross-correlation z below
Z_MIN) is placed from the stage prediction, which lands 20-500 nm off (stage undershoot per axis). Its detections can
never match (allowed error 0.5 x diameter + 5 nm) and give unmerged duplicates of objects seen in registered tiles, so
they are no longer returned; the number is reported (`unregistered_tiles_dropped`). Such a tile is still used as a
registration reference, as before (see the negative result below).

Measured in this try (twin, slot 27; ground truth used only to judge, not in the skill) - negative result, NOT adopted:
finer sampling for the 20 nm round class. Idea: a weak-phase cube is a thin edge ring about one Fresnel fringe wide
(sqrt(lambda x defocus) ~ 1.8 nm at ~1 um defocus), so on a 5-px object (15000x, 3.97 nm/px) the radius carries ~1 px =
20 % error; sample the smallest wanted size with ~9 px (28500x, 2.09 nm/px, one 9 s frame per tile = the same counts per
nm2 as the 4-frame 15000x tile, 23 images, 56-65 s). Result with the unchanged detector: seed 487 (round 20-60 nm)
F1 0.270, 99 of 441 matched, 293 returned (graded 15000x runs: 0.344 / 0.349, 151-160 matched, 437-477 returned);
seed 7 F1 0.485, 199 of 449 matched, 371 returned (15000x: 0.596-0.614, 249-256 matched, ~380 returned). Precision did
not improve (0.34 vs 0.34 on seed 487; 0.54 vs 0.67 on seed 7), so the pixel size is NOT what limits the size estimate
of the weak cubes. Part of the recall loss was an own goal: excluding unregistered tiles from the registration
references made the failure cascade (5 of 17 tiles unregistered instead of 1), so ~30 % of the area was lost.
Do not repeat: finer sampling (lo / 9) for the 20 nm class; excluding unregistered tiles as registration references.
''')

# candidates of unregistered tiles are not returned (they are still registration references, as in try 2)
sub('        tiles.append({"cmd": cmd, "c": c_k, "reg": reg, "raw": raw, "z": float(max(wts)) if wts else 0.0})\n',
    '        tiles.append({"cmd": cmd, "c": c_k, "reg": reg, "raw": raw, "z": float(max(wts)) if wts else 0.0,\n'
    '                      "unreg": not ests})\n')
sub('            if d["edge"]:\n                continue\n            q = np.array',
    '            if d["edge"] or t.get("unreg"):            # unregistered tile: position unknown to 20-500 nm, not used\n'
    '                continue\n            q = np.array')
sub('    info["n_tiles"] = len(tiles)\n',
    '    info["n_tiles"] = len(tiles)\n    info["unregistered_tiles_dropped"] = int(sum(1 for t in tiles if t.get("unreg")))\n')

open(OUT, "w", encoding="utf-8").write(s)
print("written", len(s))

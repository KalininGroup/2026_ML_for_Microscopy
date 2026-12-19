# one self-contained file for evaluate.py: measure.py + polish.py + sawada.py + thon.py + tem_thon.py
# + the TEM baseline (fallback) + submit_main.py
import re, sys
# "polish": align/submission_polish.py, the same entry plus joint_polish.py after the corrector
POLISH = sys.argv[1:] == ["polish"]
parts = []
for f in ("align/measure.py", "align/polish.py", "align/sawada.py", "align/thon.py", "align/tem_thon.py"):
    parts.append(open(f, encoding="utf-8").read())
base = open("vendor/TEM-view-hackathon-2026/challenges/02-auto-alignment/baseline_submission.py", encoding="utf-8").read()
base = base.replace("def align(tem, task):", "def tem_focus(tem, task):")
parts.append(base)
main = open("align/submit_main.py", encoding="utf-8").read()
if POLISH:
    parts.append(open("align/joint_polish.py", encoding="utf-8").read())
    old = "        knob = knob - np.median(cs, 0)\n    set_knob(tem, knob)\n"
    assert old in main
    main = main.replace(old, "        knob = knob - np.median(cs, 0)\n    knob = knob - joint_polish(image_at, knob)\n    set_knob(tem, knob)\n")
parts.append(main)
src = "\n\n".join(parts)
imports = sorted(set(re.findall(r"^(?:import|from) .*$", src, re.M)))
# our own modules are pasted in above
imports = [i for i in imports if not re.match(r"from (measure|polish|sawada|thon) ", i)]
body = re.sub(r"^(?:import|from) .*$\n", "", src, flags=re.M)
open("align/submission_polish.py" if POLISH else "align/submission.py", "w", encoding="utf-8").write("# built by align/build_submission.py\n" + "\n".join(imports) + "\n\n" + body)
print("ok")

# one self-contained file for evaluate.py: measure.py + polish.py + the TEM baseline + submit_main.py
import re
parts = []
for f in ("align/measure.py", "align/polish.py"):
    parts.append(open(f, encoding="utf-8").read())
base = open("vendor/TEM-view-hackathon-2026/challenges/02-auto-alignment/baseline_submission.py", encoding="utf-8").read()
base = base.replace("def align(tem, task):", "def tem_focus(tem, task):")
parts.append(base)
parts.append(open("align/submit_main.py", encoding="utf-8").read())
src = "\n\n".join(parts)
imports = sorted(set(re.findall(r"^(?:import|from) .*$", src, re.M)))
body = re.sub(r"^(?:import|from) .*$\n", "", src, flags=re.M)
open("align/submission.py", "w", encoding="utf-8").write("# built by align/build_submission.py\n" + "\n".join(imports) + "\n\n" + body)
print("ok")

# TEM-only test file (align/submission_tem.py, not committed) for evaluate.py: thon.py + tem_thon.py + an align() that runs only the TEM task
import re
src = "\n\n".join(open(f, encoding="utf-8").read() for f in ("align/thon.py", "align/tem_thon.py"))
src += "\n\ndef align(tem, task):\n    if task[\"id\"] == \"tem-focus-stig\":\n        tem_thon(tem, task)\n"
imports = sorted(set(re.findall(r"^(?:import|from) .*$", src, re.M)))
imports = [i for i in imports if not i.startswith("from thon ")]
body = re.sub(r"^(?:import|from) .*$\n", "", src, flags=re.M)
open("align/submission_tem.py", "w", encoding="utf-8").write("# built by align/build_submission_tem.py\n" + "\n".join(imports) + "\n\n" + body)
print("ok")

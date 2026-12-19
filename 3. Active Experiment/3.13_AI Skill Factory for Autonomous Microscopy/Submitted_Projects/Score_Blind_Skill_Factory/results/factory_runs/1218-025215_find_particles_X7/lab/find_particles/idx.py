import sys
p = sys.argv[1]
for n, l in enumerate(open(p).read().split("\n"), 1):
    if l.startswith("def ") or l.startswith("USE_") or (l[:1].isupper() and "=" in l.split("#")[0] and l.split("=")[0].strip().replace("_", "").isalnum() and l.split("=")[0].strip().isupper()):
        print(n, l[:120])

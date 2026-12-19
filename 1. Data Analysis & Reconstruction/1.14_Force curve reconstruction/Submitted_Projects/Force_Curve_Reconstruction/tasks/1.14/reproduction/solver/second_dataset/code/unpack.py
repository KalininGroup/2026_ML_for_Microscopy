"""Check both archives (paths, links, sizes, unexpected types), then extract. Usage: python -I unpack.py [--extract]"""
import os, zipfile, sys, pathlib, stat, collections
H=pathlib.Path(os.environ.get("AFM114_WORK",pathlib.Path(__file__).resolve().parents[1]/"work")); ok={".spm",".pfc",".txt",".png",".xlsx",".csv",""}
for n in ("Surface","X-AFM"):
    z=zipfile.ZipFile(H/"raw_download"/f"{n}.zip"); out=H/"unpacked"/n; tot=0; bad=[]; c=collections.Counter(); sz=collections.Counter()
    for i in z.infolist():
        p=pathlib.PurePosixPath(i.filename.replace("\\","/")); tot+=i.file_size; e=p.suffix.lower(); c[e]+=1; sz[e]+=i.file_size
        if p.is_absolute() or ".." in p.parts or ":" in i.filename or stat.S_ISLNK(i.external_attr>>16) or i.flag_bits&1: bad.append(i.filename)
        if e in (".pfc",".spm",".png",".exe",".py",".zip") or (e not in ok): print(i.file_size,i.filename)
    print(n,"members",len(z.infolist()),"unpacked bytes",tot,"suspicious",bad,dict(c),dict(sz))
    if "--extract" in sys.argv and not bad: out.mkdir(exist_ok=False); z.extractall(out); print("extracted")

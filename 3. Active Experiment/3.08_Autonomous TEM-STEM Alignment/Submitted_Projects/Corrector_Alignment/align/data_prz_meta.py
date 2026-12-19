# print the strings and numbers inside the pickled .npy members of a .prz without unpickling anything
import sys, zipfile, pickletools, io
z = zipfile.ZipFile(sys.argv[1])
for name in ("meta_data.npy", "data_model.npy", "file_format_version.npy"):
    b = z.read(name)
    hl = int.from_bytes(b[8:10], "little")
    print("==", name, b[10:10 + hl].decode().strip())
    if "|O" not in b[10:10 + hl].decode():
        continue
    out = []
    for op, arg, pos in pickletools.genops(io.BytesIO(b[10 + hl:])):
        if arg is not None and op.name not in ("BINPUT", "LONG_BINPUT", "BINGET", "LONG_BINGET", "MEMOIZE", "PROTO", "FRAME"):
            out.append(repr(arg)[:80])
    print(" | ".join(out))
